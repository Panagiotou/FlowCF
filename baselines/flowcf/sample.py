"""FlowCF in the benchmark harness (`--method flowcf`).

Trains the three steps of Section 3 on the training split, explains the same
`--num_samples` factual instances every other method is given, and writes the
cfs.csv / original_test_samples.csv that evaluate.py reads.

The flow only ever sees the black box's binary predictions on the training rows;
the black box itself is called just to label those rows, to pick the factuals, and
to score the finished counterfactuals for the validity metric (and, for the
surrogate-fidelity report of Appendix C.6 only, on held-out training rows).

Hyperparameters below are the single configuration used for every dataset
(paper Section 4.1).
"""

import json
import os
import time
import warnings

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import OrdinalEncoder

import dice_ml

from black_box import BBMLPCLF, blackbox_path
from utils_train import preprocess

from flowcf import (
    DEVICE,
    MixedFlowModel,
    _surrogate_input,
    build_immutable_mask,
    build_knn_pairs,
    build_random_pairs,
    continuous_scaler,
    encode_features,
    generate,
    train_gate,
    train_joint,
    train_surrogate,
    train_transport,
)
from multihead import (
    select_heads,
    surrogate_margins,
    train_phase1_multihead,
)
from multihead_gate import (
    sample_head_gated,
    train_head_gate,
    train_joint_multihead,
)

warnings.filterwarnings("ignore")

# ── Hyperparameters (paper Section 4.1; identical for all datasets) ────────────
SEED = 42
K_KNN = 10               # K target-class neighbours paired with each factual
FLOW_HIDDEN, FLOW_LAYERS = 128, 3          # d_F
SURROGATE_HIDDEN, SURROGATE_LAYERS = 256, 4  # d_S
LAMBDA_CAT = 1.0
LAMBDA_VAL = 2.0
LAMBDA_SPARSE = 0.3
LAMBDA_PROX = 0.375
LAMBDA_DRIFT = 0.05      # lambda_drift for H = 1 (the single-head ablation)
GATE_TEMP = 0.2          # T of Eq. 3 (annealed from 2.0 to this value)

# ── Multi-head (Section 3.1, winner-takes-all) ────────────────────────────────
# H = 8 is the paper's configuration. It uses a smaller lambda_drift than a single
# head, because the heads need more freedom to separate in Step 3 than a single
# transport does. H = 1 is the single-head model of the ablation (Table 10).
HEADS = 8
LAMBDA_DRIFT_MULTIHEAD = 0.01
VAL_MODE = "all"         # Step-1 validity hinge: "all" heads (the mean of Eq. 2's
                         # second term) or only the WTA-"assigned" head
W_MOVE = 0.375           # symmetric movement cost shared by both feature types
GATE_THR = 0.5
TAU_STEP1 = 0.85         # surrogate-confidence margin of the validity hinge
TAU_GATE = 0.9999        # ... in Steps 2 and 3, where the gate must defend validity
BATCH_SIZE, LR = 512, 1e-3
LR_FLOW_JOINT = 5e-4
EPOCHS_SURROGATE, EPOCHS_STEP1, EPOCHS_STEP2, EPOCHS_STEP3 = 3000, 3000, 2500, 1500
VAL_FRAC = 0.1           # train rows held out of the surrogate fit, to report its
                         # agreement with the black box (the test set is never used)
BAND = 0.1               # "near the decision boundary": |p_black_box - 0.5| < BAND


def surrogate_fidelity(surrogate, X_val, y_val, bb_prob_val, col_spec, cont_mu, cont_sd,
                       band=BAND):
    """Agreement of the surrogate with the black box on held-out TRAIN rows (Appendix
    C.6), overall and near the decision boundary. The test set is never used."""
    Xc, Xk, _ = encode_features(X_val, col_spec)
    with torch.no_grad():
        pred = surrogate(_surrogate_input(
            torch.tensor(Xc, dtype=torch.float32, device=DEVICE),
            torch.tensor(Xk, dtype=torch.float32, device=DEVICE), cont_mu, cont_sd)) > 0.5
    agree = pred.long().cpu().numpy().ravel() == y_val
    near = np.abs(bb_prob_val - 0.5) < band
    return {
        "surr_fid_overall": round(float(agree.mean()), 4),
        "surr_fid_near_boundary": round(float(agree[near].mean()), 4) if near.any() else None,
        "n_val": int(len(X_val)),
        "n_val_near_boundary": int(near.sum()),
    }


def _build_col_spec(feat_cols, num_cols, cat_cols, ord_enc):
    col_spec = []
    for c in feat_cols:
        if c in num_cols:
            col_spec.append({"name": c, "type": "continuous"})
        else:
            n_cats = len(ord_enc.categories_[cat_cols.index(c)])
            col_spec.append({"name": c, "type": "categorical", "n_cats": n_cats})
    return col_spec


def _encode_raw(df, feat_cols, num_cols, cat_cols, ord_enc):
    """Raw array in `feat_cols` order: continuous as floats, categorical as codes."""
    X = np.zeros((len(df), len(feat_cols)), dtype=float)
    cat_codes = ord_enc.transform(df[cat_cols].astype(str)) if cat_cols else None
    for j, c in enumerate(feat_cols):
        if c in num_cols:
            X[:, j] = df[c].astype(float).values
        else:
            X[:, j] = cat_codes[:, cat_cols.index(c)]
    return X


def main(args):
    dataname = args.dataname
    data_dir = f"data/{dataname}"
    device = args.device
    num_samples = args.num_samples

    # CLI overrides; the module constants above are the defaults.
    seed = int(getattr(args, "seed", SEED) or SEED)
    heads = int(getattr(args, "flowcf_heads", HEADS) or HEADS)
    def _opt(name, default):
        value = getattr(args, name, None)
        return default if value is None else value

    lambda_val = float(_opt("flowcf_lambda_val", LAMBDA_VAL))
    anchor = float(_opt("flowcf_anchor",
                        LAMBDA_DRIFT_MULTIHEAD if heads > 1 else LAMBDA_DRIFT))
    # Ablation and sensitivity (Appendix C.4, C.5); the defaults are the paper's model.
    steps = _opt("flowcf_steps", "full")
    pairing = _opt("flowcf_pairing", "knn")
    k_knn = int(_opt("flowcf_k", K_KNN))
    lambda_sparse = float(_opt("flowcf_lambda_sparse", LAMBDA_SPARSE))
    lambda_prox = float(_opt("flowcf_lambda_prox", LAMBDA_PROX if heads == 1 else W_MOVE))
    tag = getattr(args, "flowcf_tag", "") or ""

    np.random.seed(seed)
    torch.manual_seed(seed)

    with open(os.path.join(data_dir, "info.json")) as f:
        info = json.load(f)

    target_col = info["target_col"]
    target_class, negative_class = info["target_class"], info["negative_class"]
    target_class_index = 1

    full_cols = list(info["column_names"])
    feat_cols = [c for c in full_cols if c != target_col]
    num_cols = [full_cols[i] for i in info["num_col_idx"]]
    cat_cols = [full_cols[i] for i in info["cat_col_idx"]]

    save_path = os.path.join(args.save_path, dataname, "FlowCF", tag,
                             f"{num_samples}_samples" if num_samples > 0 else "all_samples")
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

    # ── raw arrays + the black box's binary labels ─────────────────────────────
    ord_enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    if cat_cols:
        ord_enc.fit(train_df[cat_cols].astype(str))
    col_spec = _build_col_spec(feat_cols, num_cols, cat_cols, ord_enc)

    immutable_mask = None
    if getattr(args, "immutable", False):
        imm = [c for c in info.get("immutable", []) if c in feat_cols]
        immutable_mask = build_immutable_mask(col_spec, imm)
        print(f"  immutable (never changed): {imm}")

    X_train = _encode_raw(train_df, feat_cols, num_cols, cat_cols, ord_enc)
    y_train = np.argmax(dice_model.get_output(train_df[feat_cols]), axis=1)

    test_preds = np.argmax(dice_model.get_output(test_df[feat_cols]), axis=1)
    idx_neg = np.where(test_preds != target_class_index)[0]
    if num_samples > 0:
        idx_neg = idx_neg[:num_samples]
    factuals = test_df.iloc[idx_neg].reset_index(drop=True)
    X0_test = _encode_raw(factuals, feat_cols, num_cols, cat_cols, ord_enc)

    X0_train, X1_train = X_train[y_train == 0], X_train[y_train == 1]
    print(f"  train class-0: {len(X0_train)}  class-1: {len(X1_train)}  factuals: {len(X0_test)}")

    # The surrogate is fitted on a 90% slice of train; the rest measures how well it
    # reproduces the black box. Only the surrogate holds rows out -- the flow and the
    # gate train on all of train.
    rng = np.random.RandomState(seed)
    perm = rng.permutation(len(X_train))
    val_idx, fit_idx = perm[:int(round(VAL_FRAC * len(X_train)))], perm[int(round(VAL_FRAC * len(X_train))):]
    X0_fit = X_train[fit_idx][y_train[fit_idx] == 0]
    X1_fit = X_train[fit_idx][y_train[fit_idx] == 1]

    # ── the three training steps of Section 3 ──────────────────────────────────
    start = time.time()
    cont_mu, cont_sd = continuous_scaler(X_train, col_spec)

    surrogate = train_surrogate(
        X0_fit, X1_fit, col_spec, cont_mu, cont_sd, n_epochs=EPOCHS_SURROGATE,
        batch_size=BATCH_SIZE, lr=LR, hidden=SURROGATE_HIDDEN, n_layers=SURROGATE_LAYERS)

    # Surrogate fidelity (Appendix C.6): agreement with the black box on the held-out
    # train rows, overall and near the decision boundary.
    bb_prob_val = dice_model.get_output(train_df[feat_cols].iloc[val_idx])[:, target_class_index]
    fidelity = surrogate_fidelity(surrogate, X_train[val_idx], y_train[val_idx], bb_prob_val,
                                  col_spec, cont_mu, cont_sd)
    print(f"  surrogate agreement on held-out train rows: {fidelity['surr_fid_overall']:.4f}"
          f" (near the boundary: {fidelity['surr_fid_near_boundary']},"
          f" n={fidelity['n_val_near_boundary']})")

    if pairing == "random":
        X0_pairs, X1_pairs = build_random_pairs(X0_train, X1_train, K=k_knn, seed=seed)
    else:
        X0_pairs, X1_pairs = build_knn_pairs(X0_train, X1_train, col_spec, K=k_knn)
    print(f"  pairing={pairing} K={k_knn} steps={steps} lambda_sparse={lambda_sparse} "
          f"lambda_prox={lambda_prox} lambda_val={lambda_val} lambda_drift={anchor}")

    model = MixedFlowModel(col_spec, hidden_dim=FLOW_HIDDEN, n_layers=FLOW_LAYERS,
                           num_heads=heads).to(DEVICE)

    if heads > 1:
        # ── Multi-head: winner-takes-all transport, per-head gate, per-head drift ──
        print(f"  multi-head: H={heads}, val_mode={VAL_MODE}, "
              f"lambda_drift={anchor}")
        train_phase1_multihead(
            model, X0_pairs, X1_pairs, col_spec,
            n_epochs=EPOCHS_STEP1, batch_size=BATCH_SIZE, lr=LR,
            lambda_cat=LAMBDA_CAT, aux=surrogate, cont_mu=cont_mu, cont_sd=cont_sd,
            lambda_val=lambda_val, tau_conf=TAU_STEP1, val_mode=VAL_MODE)

        gate = None                                   # steps == "dense": Step 1 only
        if steps != "dense":
            gate = train_head_gate(
                model, surrogate, X0_train, col_spec, cont_mu, cont_sd,
                tau_conf=TAU_GATE, beta=lambda_sparse, n_epochs=EPOCHS_STEP2,
                batch_size=BATCH_SIZE, lr=LR, temp1=GATE_TEMP,
                immutable_mask=immutable_mask, w_move=lambda_prox, head_mode="all")
        if steps == "full":
            model, gate, _ = train_joint_multihead(
                model, gate, surrogate, X0_train, col_spec, cont_mu, cont_sd,
                lam_anchor=anchor, tau_conf=TAU_GATE, beta=lambda_sparse,
                w_prox=0.0, w_move=lambda_prox, lr_flow=LR_FLOW_JOINT, epochs=EPOCHS_STEP3,
                batch_size=BATCH_SIZE, temp1=GATE_TEMP, immutable_mask=immutable_mask)

        # All H gated candidates, then pick ONE with the frozen surrogate. The black
        # box is never called here -- that is the access property FlowCF claims over
        # DiCoFlex, which queries it once per candidate.
        cc, ci, cs_soft, _ = sample_head_gated(
            model, gate, X0_test, col_spec, gate_thr=GATE_THR,
            temp=getattr(gate, "_infer_temp", GATE_TEMP),
            immutable_mask=immutable_mask)
        margins = surrogate_margins(surrogate, cc, cs_soft, cont_mu, cont_sd)
        pick = select_heads(margins)
        rows = np.arange(len(pick))
        cf_cont, cf_int = cc[rows, pick], ci[rows, pick]
        print(f"  selected head distribution: "
              f"{np.bincount(pick, minlength=heads).tolist()}")
    else:
        # ── Single head: the published FlowCF, unchanged ──────────────────────────
        train_transport(model, X0_pairs, X1_pairs, col_spec, surrogate, cont_mu, cont_sd,
                        n_epochs=EPOCHS_STEP1, batch_size=BATCH_SIZE, lr=LR,
                        lambda_cat=LAMBDA_CAT, lambda_val=lambda_val, tau_conf=TAU_STEP1)

        gate = None                                   # steps == "dense": Step 1 only
        if steps != "dense":
            gate = train_gate(model, surrogate, X0_train, col_spec, cont_mu, cont_sd,
                              lambda_sparse=lambda_sparse, lambda_prox=lambda_prox,
                              tau_conf=TAU_GATE, n_epochs=EPOCHS_STEP2,
                              batch_size=BATCH_SIZE, lr=LR, temp1=GATE_TEMP,
                              immutable_mask=immutable_mask)
        if steps == "full":
            model = train_joint(model, gate, surrogate, X0_train, col_spec, cont_mu, cont_sd,
                                lambda_prox=lambda_prox, lambda_drift=anchor,
                                tau_conf=TAU_GATE, n_epochs=EPOCHS_STEP3,
                                batch_size=BATCH_SIZE, lr=LR_FLOW_JOINT, temp1=GATE_TEMP,
                                immutable_mask=immutable_mask)

        cf_cont, cf_int = generate(model, gate, X0_test, col_spec, temp=GATE_TEMP,
                                   immutable_mask=immutable_mask)

    # ── decode back to the original feature space ──────────────────────────────
    cont_names = [c["name"] for c in col_spec if c["type"] == "continuous"]
    cat_names = [c["name"] for c in col_spec if c["type"] == "categorical"]
    cf_df = pd.DataFrame(index=range(len(factuals)))
    for j, c in enumerate(cont_names):
        cf_df[c] = cf_cont[:, j]
    if cat_names:
        cf_cat_str = ord_enc.inverse_transform(cf_int)
        for j, c in enumerate(cat_names):
            cf_df[c] = cf_cat_str[:, j]
    cf_df = cf_df[feat_cols]

    cf_df["id"] = list(range(len(factuals)))
    cf_df["target_prob"] = dice_model.get_output(cf_df[feat_cols])[:, target_class_index]

    cols = ["id"] + feat_cols
    cf_df[cols + ["target_prob"]].to_csv(os.path.join(save_path, "cfs.csv"), index=False)

    factuals_out = factuals.copy()
    factuals_out["id"] = list(range(len(factuals)))
    factuals_out[cols].to_csv(os.path.join(save_path, "original_test_samples.csv"), index=False)

    # Surrogate vs. black box on the returned counterfactuals (Appendix C.6).
    oh = [np.eye(c["n_cats"], dtype=np.float32)[cf_int[:, j]]
          for j, c in enumerate(c for c in col_spec if c["type"] == "categorical")]
    cf_oh = np.concatenate(oh, axis=1) if oh else np.zeros((len(cf_cont), 0), np.float32)
    with torch.no_grad():
        surr_p = surrogate(_surrogate_input(
            torch.tensor(cf_cont, dtype=torch.float32, device=DEVICE),
            torch.tensor(cf_oh, device=DEVICE), cont_mu, cont_sd)).cpu().numpy().ravel()
    bb_valid = cf_df["target_prob"].to_numpy() > 0.5
    run_config = {
        "seed": seed, "heads": heads, "steps": steps, "pairing": pairing, "K": k_knn,
        "lambda_val": lambda_val, "lambda_sparse": lambda_sparse,
        "lambda_prox": lambda_prox, "lambda_drift": anchor,
        **fidelity,
        "validity_surrogate": round(float((surr_p > 0.5).mean()), 4),
        "validity_black_box": round(float(bb_valid.mean()), 4),
        "agree_surr_bb_cf": round(float(((surr_p > 0.5) == bb_valid).mean()), 4),
        "runtime_s": round(time.time() - start, 1),
    }
    with open(os.path.join(save_path, "run_config.json"), "w") as f:
        json.dump(run_config, f, indent=2)

    print(f"Time: {time.time() - start:.1f}s")
    print(f"Saved counterfactuals to {save_path}")
