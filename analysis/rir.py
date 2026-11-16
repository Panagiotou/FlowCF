"""Recourse invalidation rate (Appendix C.7, Table 13), Pawelczyk et al. (ICLR 2023):

    IR(x') = E_eps[ h(x') - h(x' + eps) ],   eps ~ N(0, sigma^2 I),  sigma^2 = 0.01,

on features min-max scaled to [0, 1], with hard labels, 10,000 draws per valid
counterfactual, averaged over the valid counterfactuals. Three variants:

  (a) changed  noise only on the numerical features the counterfactual changed
  (b) all      noise on all numerical features
  (c) paper    noise on all features, one-hot categorical columns included, as in
               Pawelczyk et al.

    python analysis/rir.py --root counterfactual_results
"""

import argparse
import os
import sys

import pandas as pd
import torch

sys.path.insert(0, os.getcwd())
from analysis.common import (DATASETS, DEVICE, METHODS, SEEDS, black_box, load_valid,
                             run_dir, save, spec, table)

SIGMA2 = 0.01
DRAWS = 10_000
ROWS_PER_BATCH = 200_000


def main():
    p = argparse.ArgumentParser(description="Recourse invalidation rate")
    p.add_argument("--root", default="counterfactual_results")
    p.add_argument("--methods", default=",".join(METHODS),
                   help="Comma-separated result folders.")
    p.add_argument("--datasets", default=",".join(DATASETS))
    args = p.parse_args()
    methods = args.methods.split(",")

    gen = torch.Generator(device=DEVICE)
    gen.manual_seed(0)
    rows = []
    for ds in args.datasets.split(","):
        _, _, num, _, _ = spec(ds)
        for seed in SEEDS:
            bb = black_box(ds, seed)
            for m in methods:
                path = run_dir(args.root, seed, ds, m)
                if not os.path.exists(f"{path}/cfs.csv"):
                    print(f"  missing {path}")
                    continue
                cf, x, tp, _ = load_valid(path, ds)
                if not len(cf):
                    continue
                X, pos = bb.encode(cf, bb.encoding_for(cf, tp))
                changed = torch.tensor(cf[num].to_numpy(float) != x[num].to_numpy(float),
                                       dtype=torch.float32, device=DEVICE)
                out = {}
                for mode in ("changed", "all", "paper"):
                    mask = changed if mode == "changed" else torch.ones_like(changed)
                    inval = torch.empty(len(X), device=DEVICE)
                    step = max(1, ROWS_PER_BATCH // DRAWS)
                    for s in range(0, len(X), step):
                        xb = X[s:s + step].repeat_interleave(DRAWS, 0)
                        if mode == "paper":
                            xb += torch.randn(xb.shape, device=DEVICE, generator=gen) * SIGMA2 ** 0.5
                        else:
                            eps = torch.randn(len(xb), len(pos), device=DEVICE, generator=gen)
                            xb[:, pos] += (eps * SIGMA2 ** 0.5
                                           * mask[s:s + step].repeat_interleave(DRAWS, 0))
                        ok = (bb.prob_encoded(xb) > 0.5).float().view(-1, DRAWS).mean(1)
                        inval[s:s + step] = 1 - ok
                    out[mode] = inval.mean().item()
                rows.append(dict(dataset=ds, seed=seed, method=m, n_valid=len(cf),
                                 rir_changed=out["changed"], rir_all=out["all"],
                                 rir_paper=out["paper"]))
            print(f"  done {ds} seed {seed}", flush=True)
    df = pd.DataFrame(rows)
    print("saved", save(df, "rir_per_run.csv"))

    pd.set_option("display.width", 250)
    for key, title in [("rir_changed", "(a) noise on the changed numerical features"),
                       ("rir_all", "(b) noise on all numerical features"),
                       ("rir_paper", "(c) noise on all features")]:
        print(f"\n=== Recourse invalidation rate {title} ===")
        print(table(df, key, methods).to_string())


if __name__ == "__main__":
    main()
