"""Sparsity under a tolerance, displacement, total sparsity and Gower distance
(Section 5.1, Table 5; Appendix C.1, Table 7; Appendix C.2, Table 8).

    python analysis/extra_metrics.py --root counterfactual_results

Computed from the saved counterfactuals only; no model is needed.

  sp@eps        share of numerical features changed by more than eps training-set
                standard deviations (eps = 0 is the exact metric of Table 3)
  sp@precision  a change counts only if it survives rounding to the number of
                decimals the feature is recorded with in the training data
  disp          average displacement, in standard deviations, of the CHANGED
                numerical features
  total         share of all features changed
  gower         Gower distance: 0/1 per categorical feature, |change| / range per
                numerical feature, averaged over all features
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.getcwd())
from analysis.common import DATASETS, METHODS, SEEDS, load_valid, run_dir, save, spec, table

EPS = [0.0, 0.01, 0.1, 0.5]


def decimals(col):
    def d(v):
        s = str(v).strip()
        if "e" in s.lower():
            return 10
        return len(s.split(".")[1].rstrip("0")) if "." in s else 0
    return min(10, int(col.dropna().map(d).max()))


def metrics(cf, x, ds, dec):
    info, cols, num, cat, sd = spec(ds)
    r = {}
    a, b = cf[num].to_numpy(float), x[num].to_numpy(float)
    d = np.abs(a - b) / sd
    for e in EPS:
        r[f"sp@{e}"] = (d > e).mean() if num else np.nan
    changed = d > 0
    r["disp"] = d[changed].mean() if changed.any() else np.nan
    if num:
        prec = np.stack([np.round(a[:, i], dec[i]) != np.round(b[:, i], dec[i])
                         for i in range(len(num))], axis=1)
        r["sp@precision"] = prec.mean()
    else:
        r["sp@precision"] = np.nan

    cat_diff = (cf[cat].to_numpy() != x[cat].to_numpy()          # as in evaluate.py
                if cat else np.zeros((len(cf), 0), bool))
    r["total"] = np.concatenate([a != b, cat_diff], axis=1).mean()
    rng = np.array([float(info["num_max"][c]) - float(info["num_min"][c]) for c in num])
    rng[rng == 0] = 1.0
    num_gower = (np.abs(a - b) / rng).sum(1) if num else 0.0
    r["gower"] = float(np.mean((num_gower + cat_diff.sum(1)) / len(cols)))
    return r


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--root", default="counterfactual_results")
    p.add_argument("--methods", default=",".join(METHODS),
                   help="Comma-separated result folders.")
    p.add_argument("--datasets", default=",".join(DATASETS))
    args = p.parse_args()
    methods = args.methods.split(",")

    rows = []
    for ds in args.datasets.split(","):
        _, _, num, _, _ = spec(ds)
        raw = pd.read_csv(f"data/{ds}/train.csv", dtype=str)
        dec = [decimals(raw[c]) for c in num]
        for seed in SEEDS:
            for m in methods:
                path = run_dir(args.root, seed, ds, m)
                if not os.path.exists(f"{path}/cfs.csv"):
                    print(f"  missing {path}")
                    continue
                cf, x, _, _ = load_valid(path, ds)
                rows.append(dict(dataset=ds, seed=seed, method=m, n_valid=len(cf),
                                 **metrics(cf, x, ds, dec)))
    df = pd.DataFrame(rows)
    print("saved", save(df, "extra_metrics_per_run.csv"))

    pd.set_option("display.width", 250)
    for key, title in [("sp@0.0", "Sparsity Num, exact"),
                       ("sp@precision", "Sparsity Num at the data precision"),
                       ("sp@0.01", "Sparsity Num, eps = 0.01"),
                       ("sp@0.1", "Sparsity Num, eps = 0.1 (Table 7, top)"),
                       ("sp@0.5", "Sparsity Num, eps = 0.5"),
                       ("disp", "Displacement of the changed numerical features (Table 7, bottom)"),
                       ("total", "Total sparsity (Table 8, top)"),
                       ("gower", "Gower distance (Table 8, bottom)")]:
        print(f"\n=== {title} ===")
        print(table(df, key, methods).to_string())


if __name__ == "__main__":
    main()
