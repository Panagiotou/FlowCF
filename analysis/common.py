"""Shared helpers for the analyses of the appendix (run from the repository root).

Results are expected in the layout of the README's seed loop,

    <root>/seed<s>/<dataset>/<folder>/1000_samples/{cfs.csv, original_test_samples.csv,
                                                     results.csv, run_config.json}

where <folder> is a method's result folder (e.g. FlowCF, NICE, NICE/sparsity_surrogate,
FlowCF/<tag>). Valid counterfactuals are selected exactly as evaluate.py does
(target_prob > 0.5, matched to the factual by id).

Tables follow the paper's convention: per dataset, the mean and population standard
deviation over seeds; the "Mean" row is the mean of the per-dataset means, +- the
mean of the per-dataset standard deviations.
"""

import json
import os
from functools import lru_cache

import numpy as np
import pandas as pd
import torch

DATASETS = ["adult", "bank", "default", "lending-club", "magic", "htru2"]
SEEDS = [42, 43, 44]
# Result folders of the methods of Tables 3 and 4, in the order of the paper.
METHODS = ["Wachter", "DiCE", "Revise", "CCHVAE", "TABCF", "DiCoFlex", "NICE", "FlowCF"]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def run_dir(root, seed, ds, folder, n=1000):
    return os.path.join(root, f"seed{seed}", ds, folder, f"{n}_samples")


@lru_cache(maxsize=None)
def spec(ds):
    """(info, feature columns, numerical, categorical, train SD of numerical)."""
    with open(f"data/{ds}/info.json") as f:
        info = json.load(f)
    cols = [c for c in info["column_names"] if c != info["target_col"]]
    num = [cols[i] for i in info["num_col_idx"]]
    cat = [cols[i] for i in info["cat_col_idx"]]
    train = pd.read_csv(f"data/{ds}/train.csv")
    sd = train[num].astype(float).std(ddof=0).replace(0, 1.0).to_numpy()
    return info, cols, num, cat, sd


def load_valid(path, ds):
    """Valid CFs and their factuals, row-aligned: (cf_df, x_df, target_prob, n_factuals)."""
    _, cols, _, _, _ = spec(ds)
    cf = pd.read_csv(f"{path}/cfs.csv", index_col=False)
    x = pd.read_csv(f"{path}/original_test_samples.csv", index_col=False)
    j = cf[cf.target_prob > 0.5].merge(x, on="id", suffixes=("_cf", "_x"))
    cf_df = pd.DataFrame({c: j[c + "_cf"].to_numpy() for c in cols})
    x_df = pd.DataFrame({c: j[c + "_x"].to_numpy() for c in cols})
    return cf_df, x_df, j["target_prob"].to_numpy(), len(x)


def table(df, key, methods, higher=False, nd=3):
    """Per-dataset mean +- population SD over seeds, and the Mean row, as text."""
    datasets = [d for d in DATASETS if d in set(df.dataset)]
    g = df.groupby(["dataset", "method"])[key]
    mu = g.mean().unstack("method").reindex(index=datasets, columns=methods)
    sd = g.agg(lambda v: np.std(v, ddof=0)).unstack("method").reindex(index=datasets,
                                                                      columns=methods)
    mu.loc["Mean"], sd.loc["Mean"] = mu.mean(), sd.mean()
    out = mu.apply(lambda c: c.map(f"{{:.{nd}f}}".format)) + " +- " \
        + sd.apply(lambda c: c.map("{:.3f}".format))
    best = mu.idxmax(axis=1) if higher else mu.idxmin(axis=1)
    out["best"] = best
    return out


@lru_cache(maxsize=4)
def black_box(ds, seed):
    return BlackBox(ds, seed)


class BlackBox:
    """The benchmark black box of one dataset and seed, behind DiCE's ohe-min-max
    encoder, which scales every numerical feature to [0, 1] on the training data."""

    def __init__(self, ds, seed):
        import dice_ml
        from black_box import BBMLPCLF, blackbox_path
        from utils_train import preprocess

        info, cols, num, cat, _ = spec(ds)
        data_dir = f"data/{ds}"
        X, _, _, _, _ = preprocess(data_dir, task_type=info["task_type"],
                                   cat_encoding="one-hot", num_encoding="minmax")
        model = BBMLPCLF(X[0].shape[-1]).to(DEVICE)
        model.load_state_dict(torch.load(blackbox_path(data_dir, seed), map_location=DEVICE))
        model.eval()
        for p in model.parameters():
            p.requires_grad = False
        train = pd.read_csv(f"{data_dir}/train.csv")
        tc = info["target_col"]
        labelled = train.copy()
        labelled[tc] = labelled[tc].map({info["target_class"]: 1, info["negative_class"]: 0})
        data = dice_ml.data.Data(dataframe=labelled, outcome_name=tc, continuous_features=num)
        self.wrapped = dice_ml.Model(model, backend="PYT", model_type="classifier",
                                     func="ohe-min-max", device=DEVICE)
        dice_ml.Dice(data, self.wrapped, method="gradient")   # wires the encoder
        self.model, self.cols, self.num = model, cols, num

        # One-hot column order of the CARLA wrappers (categories sorted as numbers
        # where possible), as an alternative to DiCE's; see `encoding_for`.
        dice_cols = list(self.wrapped.transformer.transform(train[cols].head(1)).columns)
        carla = list(num)
        for c in cat:
            vals = list(train[c].unique())
            try:
                vals = sorted(vals, key=float)
            except (TypeError, ValueError):
                vals = sorted(vals, key=str)
            carla += [f"{c}_{v}" for v in vals]
        self._carla_idx = (torch.tensor([dice_cols.index(c) for c in carla], device=DEVICE)
                           if sorted(carla) == sorted(dice_cols) else None)

    def encode(self, df, carla_order=False):
        """Encoded rows as a tensor, and the positions of the numerical columns."""
        enc = self.wrapped.transformer.transform(df[self.cols])
        pos = [enc.columns.get_loc(c) for c in self.num]
        X = torch.tensor(enc.to_numpy(), dtype=torch.float32, device=DEVICE)
        if carla_order:
            X = X.index_select(1, self._carla_idx)
        return X, pos

    @torch.no_grad()
    def prob_encoded(self, X):
        return self.model(X)[:, 1]

    def encoding_for(self, cf, target_prob, tol=1e-4):
        """The one-hot column order in which the black box reproduces the target_prob
        that the method's sampler stored (the CARLA baselines and the DiCE encoder
        order categories differently), so each method is scored as in evaluate.py."""
        for carla_order in (False, True):
            if carla_order and self._carla_idx is None:
                continue
            X, _ = self.encode(cf, carla_order)
            if np.abs(self.prob_encoded(X).cpu().numpy() - target_prob).max() < tol:
                return carla_order
        raise ValueError("stored target_prob not reproduced by the black box")


def save(df, name, out_dir="analysis/results"):
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, name)
    df.to_csv(path, index=False)
    return path
