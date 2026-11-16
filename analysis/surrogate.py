"""Surrogate fidelity (Appendix C.6, Table 12), from the run_config.json that FlowCF
writes next to its counterfactuals.

  surr_fid_overall        agreement of S with the black box on held-out training rows
  surr_fid_near_boundary  ... on those rows with |p_black_box - 0.5| < 0.1
  agree_surr_bb_cf        ... on the counterfactuals FlowCF returns
  validity_surrogate      validity according to S
  validity_black_box      validity according to the black box

    python analysis/surrogate.py --root counterfactual_results [--folder FlowCF]
"""

import argparse
import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.getcwd())
from analysis.common import DATASETS, SEEDS, run_dir

KEYS = ["surr_fid_overall", "surr_fid_near_boundary", "agree_surr_bb_cf",
        "validity_surrogate", "validity_black_box"]


def main():
    p = argparse.ArgumentParser(description="Surrogate fidelity")
    p.add_argument("--root", default="counterfactual_results")
    p.add_argument("--folder", default="FlowCF")
    args = p.parse_args()

    rows = []
    for ds in DATASETS:
        for seed in SEEDS:
            f = os.path.join(run_dir(args.root, seed, ds, args.folder), "run_config.json")
            if not os.path.exists(f):
                print(f"  missing {f}")
                continue
            with open(f) as fh:
                r = json.load(fh)
            rows.append(dict(dataset=ds, seed=seed, **{k: r.get(k) for k in KEYS}))
    df = pd.DataFrame(rows)
    t = df.groupby("dataset")[KEYS].mean().reindex([d for d in DATASETS if d in set(df.dataset)])
    t.loc["Mean"] = t.mean()
    pd.set_option("display.width", 250)
    print(t.round(3).to_string())


if __name__ == "__main__":
    main()
