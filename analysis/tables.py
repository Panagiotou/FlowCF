"""Main metrics of any set of runs, per dataset and averaged over datasets, from the
results.csv that evaluate.py writes (Tables 3, 4, 6, 9, 10 and 11).

    # Tables 3 and 4
    python analysis/tables.py --root counterfactual_results
    # Table 9: NICE as published vs. label-only vs. FlowCF
    python analysis/tables.py --methods NICE,NICE/sparsity_surrogate,FlowCF
    # Tables 10 and 11: ablation and sensitivity runs (analysis/run_ablation.sh)
    python analysis/tables.py --methods FlowCF,FlowCF/h8_dense,FlowCF/h8_frozen,...
"""

import argparse
import os
import sys

import pandas as pd

sys.path.insert(0, os.getcwd())
from analysis.common import DATASETS, METHODS, SEEDS, run_dir, table

KEYS = {"Validity ↑": True, "Sparsity Cat ↓": False, "Sparsity Num ↓": False,
        "Prox Num ↓": False}


def main():
    p = argparse.ArgumentParser(description="Collect results.csv into tables")
    p.add_argument("--root", default="counterfactual_results")
    p.add_argument("--methods", default=",".join(METHODS),
                   help="Comma-separated result folders.")
    p.add_argument("--datasets", default=",".join(DATASETS))
    args = p.parse_args()
    methods = args.methods.split(",")

    rows = []
    for ds in args.datasets.split(","):
        for seed in SEEDS:
            for m in methods:
                csv = os.path.join(run_dir(args.root, seed, ds, m), "results.csv")
                if not os.path.exists(csv):
                    print(f"  missing {csv}")
                    continue
                r = pd.read_csv(csv, index_col=0).iloc[0]
                rows.append(dict(dataset=ds, seed=seed, method=m, **{k: r[k] for k in KEYS}))
    df = pd.DataFrame(rows)

    pd.set_option("display.width", 250)
    for key, higher in KEYS.items():
        print(f"\n=== {key} ===")
        print(table(df, key, methods, higher=higher).to_string())


if __name__ == "__main__":
    main()
