"""NICE (Brughmans et al.) in the benchmark harness (`--method nice`).

Two settings:

  --nice_scorer blackbox   (default) NICE as published, searching on the prediction
                           scores of the black box (Section 4.3, Tables 3-6).
  --nice_scorer surrogate  label-only NICE (Appendix C.3): it searches on FlowCF's
                           surrogate S instead, fitted exactly as FlowCF fits it on the
                           black box's labels, so both methods have the same access.

The algorithm is upstream's, vendored unmodified under ./NICE/
(github.com/ADMAntwerp/NICE @ 0122ec3, Apache-2.0); this file only connects it to the
harness. The NICE(...) call follows the paper:

  nearest unlike neighbour x_n from the TRAIN set with y_n == f(x_n) -> justified_cf=True
  HEOM: 0/1 per categorical, |a-b|/range per numerical               -> distance_metric="HEOM",
                                                                        num_normalization="minmax"
  NICE(spars): largest rise in the target score                      -> optimization="sparsity"
  copy one x_n value at a time until the class flips

Copied values come straight from x_n and untouched ones from the factual, so unchanged
features stay exactly equal to the factual.
"""

import json
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import OrdinalEncoder
from tqdm import tqdm

import dice_ml

from black_box import BBMLPCLF, blackbox_path
from evaluate import results_dir
from utils_train import preprocess
from flowcf import (
    DEVICE,
    _col_indices,
    _surrogate_input,
    continuous_scaler,
    encode_features,
    train_surrogate,
)
# The label-only variant must use FlowCF's surrogate, so its recipe is imported.
from baselines.flowcf.sample import (
    BATCH_SIZE,
    EPOCHS_SURROGATE,
    LR,
    SEED,
    SURROGATE_HIDDEN,
    SURROGATE_LAYERS,
    VAL_FRAC,
    _build_col_spec,
    _encode_raw,
    surrogate_fidelity,
)

warnings.filterwarnings("ignore")

UPSTREAM_COMMIT = "0122ec374f388bce2f3556e0afa185ba603722e3"
_NICE_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "NICE")

# The harness target class. NICE's default target_class='other' means "opposite of
# what predict_fn says about x", and S can disagree with the black box on a factual,
# which would send the search towards class 0.
TARGET_INDEX = 1


def load_nice():
    """Import the vendored package on demand, so other methods never see it."""
    if _NICE_ROOT not in sys.path:
        sys.path.insert(0, _NICE_ROOT)
    from nice import NICE
    return NICE


def surrogate_predict_fn(surrogate, col_spec, cont_mu, cont_sd, chunk=8192):
    """predict_fn over raw arrays: [P(class 0), P(class 1)] from the surrogate S."""
    def predict(X):
        probs = []
        for start in range(0, len(X), chunk):
            cont, cat_oh, _ = encode_features(X[start:start + chunk], col_spec)
            with torch.no_grad():
                inp = _surrogate_input(torch.as_tensor(cont, dtype=torch.float32, device=DEVICE),
                                       torch.as_tensor(cat_oh, dtype=torch.float32, device=DEVICE),
                                       cont_mu, cont_sd)
                probs.append(surrogate(inp).cpu().numpy().ravel())
        p = np.concatenate(probs).astype(np.float64)
        return np.stack([1.0 - p, p], axis=1)
    return predict


def codes_to_frame(X, feat_cols, num_cols, cat_cols, ord_enc):
    """Raw array (floats + categorical codes) to the DataFrame the harness expects."""
    out = {}
    for j, c in enumerate(feat_cols):
        if c in num_cols:
            out[c] = X[:, j].astype(np.float64)
        else:
            out[c] = ord_enc.categories_[cat_cols.index(c)][X[:, j].astype(int)]
    return pd.DataFrame(out, columns=feat_cols)


def blackbox_predict_fn(dice_model, feat_cols, num_cols, cat_cols, ord_enc):
    """predict_fn over raw arrays from the black box itself (NICE as published).

    NICE decides the class by argmax over class probabilities. The harness black box
    has one sigmoid per output, so its two outputs need not sum to one, and the harness
    calls a CF valid when the target output exceeds 0.5. NICE therefore gets [1 - p, p]
    for the target output p, as in the surrogate setting.
    """
    def predict(X):
        out = np.asarray(dice_model.get_output(codes_to_frame(X, feat_cols, num_cols, cat_cols, ord_enc)))
        p = out[:, TARGET_INDEX].astype(np.float64)
        return np.stack([1.0 - p, p], axis=1)
    return predict


def explain_all(explainer, X0):
    """Run NICE on each factual. Returns (counterfactuals, n_nn_equals_factual).

    Upstream raises on an empty search space, which happens only when the nearest
    neighbour IS the factual: possible under S, when S already calls a factual class 1
    and that exact row is in train. There is nothing to copy, so the factual comes back
    unchanged and scores as invalid unless the black box disagrees.
    """
    cfs, n_same = [], 0
    for i in tqdm(range(len(X0)), desc="NICE", ncols=80):
        x = X0[i:i + 1].copy()
        try:
            cfs.append(explainer.explain(x, target_class=[TARGET_INDEX]))
        except ValueError:
            nn = explainer.nearest_neighbour.find_neighbour(explainer.data.X)
            if not np.array_equal(nn, x):
                raise
            cfs.append(x)
            n_same += 1
    return np.vstack(cfs).astype(np.float64), n_same


def decode_cfs(X_cf, X0, factuals, feat_cols, num_cols, cat_cols, ord_enc):
    """CFs in the original feature space. A category NICE left alone keeps the factual's
    own string, which also covers test categories the encoder never saw (code -1)."""
    cf_df = codes_to_frame(X_cf, feat_cols, num_cols, cat_cols, ord_enc)
    for c in cat_cols:
        j = feat_cols.index(c)
        kept = X_cf[:, j] == X0[:, j]
        cf_df.loc[kept, c] = factuals[c].astype(str).to_numpy()[kept]
    return cf_df


def main(args):
    dataname = args.dataname
    data_dir = f"data/{dataname}"
    device = args.device
    num_samples = args.num_samples
    optimization = getattr(args, "nice_optimization", "sparsity")
    scorer = getattr(args, "nice_scorer", "blackbox")

    # Same seeding as FlowCF's sampler, so S gets the same recipe for a given seed.
    seed = int(getattr(args, "seed", SEED))
    np.random.seed(seed)
    torch.manual_seed(seed)

    with open(os.path.join(data_dir, "info.json")) as f:
        info = json.load(f)

    target_col = info["target_col"]
    target_class, negative_class = info["target_class"], info["negative_class"]

    full_cols = list(info["column_names"])
    feat_cols = [c for c in full_cols if c != target_col]
    num_cols = [full_cols[i] for i in info["num_col_idx"]]
    cat_cols = [full_cols[i] for i in info["cat_col_idx"]]

    save_path = results_dir(args.save_path, dataname, "nice", num_samples, args)
    os.makedirs(save_path, exist_ok=True)

    # ── black box + the one-hot/min-max encoder it was trained with ────────────
    X_num_cat_ohe, _, _, _, _ = preprocess(
        data_dir, task_type=info["task_type"], cat_encoding="one-hot", num_encoding="minmax")
    black_box = BBMLPCLF(X_num_cat_ohe[0].shape[-1]).to(device)
    black_box.load_state_dict(torch.load(blackbox_path(data_dir, seed)))
    for p in black_box.parameters():
        p.requires_grad = False
    black_box.eval()

    train_df = pd.read_csv(f"{data_dir}/train.csv")
    test_df = pd.read_csv(f"{data_dir}/test.csv")

    train_df_dice = train_df.copy()
    train_df_dice[target_col] = train_df_dice[target_col].map({target_class: 1, negative_class: 0})
    data_dice = dice_ml.data.Data(dataframe=train_df_dice, outcome_name=target_col,
                                  continuous_features=num_cols)
    dice_model = dice_ml.Model(black_box, backend="PYT", model_type="classifier",
                               func="ohe-min-max", device=device)
    dice_ml.Dice(data_dice, dice_model, method="gradient")  # wires the encoder

    # ── raw arrays, black-box labels, and the same factuals as every other method ─
    ord_enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    if cat_cols:
        ord_enc.fit(train_df[cat_cols].astype(str))
    col_spec = _build_col_spec(feat_cols, num_cols, cat_cols, ord_enc)

    X_train = _encode_raw(train_df, feat_cols, num_cols, cat_cols, ord_enc)
    ytr_pred = np.argmax(dice_model.get_output(train_df[feat_cols]), axis=1)

    test_preds = np.argmax(dice_model.get_output(test_df[feat_cols]), axis=1)
    idx_neg = np.where(test_preds != TARGET_INDEX)[0]
    if num_samples > 0:
        idx_neg = idx_neg[:num_samples]
    factuals = test_df.iloc[idx_neg].reset_index(drop=True)
    X0_test = _encode_raw(factuals, feat_cols, num_cols, cat_cols, ord_enc)

    # y_train for NICE's y_n == f(x_n) check is the true training label.
    y_train = train_df_dice[target_col].to_numpy()
    if pd.isna(y_train).any():
        raise ValueError(f"{dataname}: train labels outside target/negative class")
    y_train = y_train.astype(int)

    # ── the score NICE searches on ──────────────────────────────────────────────
    start = time.time()
    fidelity = {}
    if scorer == "surrogate":
        # Fitted exactly as in FlowCF: 90% of train, on the black box's labels only.
        rng = np.random.RandomState(seed)
        perm = rng.permutation(len(X_train))
        n_val = int(round(VAL_FRAC * len(X_train)))
        val_idx, fit_idx = perm[:n_val], perm[n_val:]
        cont_mu, cont_sd = continuous_scaler(X_train, col_spec)
        surrogate = train_surrogate(
            X_train[fit_idx][ytr_pred[fit_idx] == 0], X_train[fit_idx][ytr_pred[fit_idx] == 1],
            col_spec, cont_mu, cont_sd, n_epochs=EPOCHS_SURROGATE, batch_size=BATCH_SIZE,
            lr=LR, hidden=SURROGATE_HIDDEN, n_layers=SURROGATE_LAYERS)
        bb_prob_val = dice_model.get_output(train_df[feat_cols].iloc[val_idx])[:, TARGET_INDEX]
        fidelity = surrogate_fidelity(surrogate, X_train[val_idx], ytr_pred[val_idx],
                                      bb_prob_val, col_spec, cont_mu, cont_sd)
        predict_fn = surrogate_predict_fn(surrogate, col_spec, cont_mu, cont_sd)
    else:
        predict_fn = blackbox_predict_fn(dice_model, feat_cols, num_cols, cat_cols, ord_enc)

    # ── NICE ────────────────────────────────────────────────────────────────────
    cont_idx, cat_specs = _col_indices(col_spec)
    NICE = load_nice()
    explainer = NICE(
        predict_fn=predict_fn,
        X_train=X_train.copy(),
        cat_feat=[i for i, _ in cat_specs],
        num_feat=cont_idx,
        y_train=y_train,
        optimization=optimization,
        justified_cf=True,
        distance_metric="HEOM",
        num_normalization="minmax",
    )
    print(f"NICE({optimization}) scored by the {scorer}: {len(X0_test)} factuals")

    explain_start = time.time()
    X_cf, n_same = explain_all(explainer, X0_test)
    explain_s = time.time() - explain_start
    if X_cf.shape != X0_test.shape:
        raise RuntimeError(f"NICE returned {X_cf.shape}, expected {X0_test.shape}")

    # ── decode + save, same files as every other method ─────────────────────────
    cf_df = decode_cfs(X_cf, X0_test, factuals, feat_cols, num_cols, cat_cols, ord_enc)
    target_probs = dice_model.get_output(cf_df)[:, TARGET_INDEX]
    cf_df["id"] = list(range(len(factuals)))
    cf_df["target_prob"] = target_probs

    cols = ["id"] + feat_cols
    cf_df[cols + ["target_prob"]].to_csv(os.path.join(save_path, "cfs.csv"), index=False)

    factuals_out = factuals.copy()
    factuals_out["id"] = list(range(len(factuals)))
    factuals_out[cols].to_csv(os.path.join(save_path, "original_test_samples.csv"), index=False)

    with open(os.path.join(save_path, "run_config.json"), "w") as f:
        json.dump({
            "method": "nice", "optimization": optimization, "scorer": scorer, "seed": seed,
            "upstream_commit": UPSTREAM_COMMIT,
            "n_factuals": len(X0_test),
            "n_nn_equals_factual": n_same,
            "validity_scorer": round(float((predict_fn(X_cf)[:, TARGET_INDEX] > 0.5).mean()), 4),
            "validity_black_box": round(float((np.asarray(target_probs) > 0.5).mean()), 4),
            **fidelity,
            "explain_s": round(explain_s, 1),
            "runtime_s": round(time.time() - start, 1),
        }, f, indent=2)

    print(f"Time: {time.time() - start:.1f}s (explaining {explain_s:.1f}s)")
    print(f"Saved counterfactuals to {save_path}")
