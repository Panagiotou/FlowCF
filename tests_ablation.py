"""Checks for the FlowCF ablation and sensitivity options (Appendix C.4, C.5).

    python tests_ablation.py

Needs no data or black box. Covers the Step-1-only path (no gate), random pairing,
and that every option defaults to the paper's configuration.
"""

import sys

import numpy as np
import torch

import evaluate
import main as entry
from flowcf import (
    DEVICE, MixedFlowModel, build_knn_pairs, build_random_pairs, encode_features, generate,
)
from multihead_gate import sample_head_gated

FAILED = []


def check(name, cond, detail=""):
    print(f"  [{'ok' if cond else 'FAIL'}] {name}" + (f"  {detail}" if detail else ""))
    if not cond:
        FAILED.append(name)


rng = np.random.RandomState(0)
COL_SPEC = [{"name": "c0", "type": "continuous"},
            {"name": "k0", "type": "categorical", "n_cats": 3},
            {"name": "c1", "type": "continuous"}]
X = np.zeros((50, 3), dtype=np.float32)
X[:, 0], X[:, 2] = rng.randn(50), rng.randn(50)
X[:, 1] = rng.randint(0, 3, 50)

print("[1] steps=dense: no gate, every feature open")
torch.manual_seed(0)
model = MixedFlowModel(COL_SPEC, hidden_dim=16, n_layers=2).to(DEVICE).eval()
cf_cont, cf_int = generate(model, None, X, COL_SPEC)
Xc, Xk, Xk_int = encode_features(X, COL_SPEC)
with torch.no_grad():
    v, logits = model(torch.tensor(Xc, device=DEVICE), torch.tensor(Xk, device=DEVICE),
                      torch.zeros(len(X), 1, device=DEVICE))
check("numerical features move by the full transport x + v",
      np.allclose(cf_cont, Xc + v.cpu().numpy(), atol=1e-6))
check("categorical features take the predicted category",
      np.array_equal(cf_int[:, 0], logits[0].argmax(1).cpu().numpy()))

torch.manual_seed(0)
mh = MixedFlowModel(COL_SPEC, hidden_dim=16, n_layers=2, num_heads=4).to(DEVICE).eval()
cc, ci, _, mask = sample_head_gated(mh, None, X, COL_SPEC)
check("multi-head: one open mask per head and feature",
      mask.shape == (len(X), 4, len(COL_SPEC)) and mask.min() == 1.0, str(mask.shape))

print("[2] pairing=random: K uniformly random target-class partners")
X0, X1 = X[:20], X[20:]
r0, r1 = build_random_pairs(X0, X1, K=3, seed=1)
check("K partners per factual", len(r0) == 60 and np.array_equal(r0[::3], X0))
check("partners are target-class rows", all(any(np.array_equal(p, q) for q in X1) for p in r1))
check("seeded", np.array_equal(r1, build_random_pairs(X0, X1, K=3, seed=1)[1]))
k0, _ = build_knn_pairs(X0, X1, COL_SPEC, K=3)
check("same factual layout as kNN pairing", np.array_equal(k0, r0))

print("[3] defaults are the paper's configuration")
argv, sys.argv = sys.argv, ["tests_ablation.py"]
args = entry.get_args()
sys.argv = argv
check("all three steps, kNN pairing", args.flowcf_steps == "full" and args.flowcf_pairing == "knn")
check("no weight overrides",
      all(getattr(args, a) is None for a in
          ("flowcf_k", "flowcf_lambda_sparse", "flowcf_lambda_prox", "flowcf_lambda_val",
           "flowcf_anchor")))
check("default run writes to FlowCF/", evaluate.method_folder("flowcf", args) == "FlowCF")
args.flowcf_tag = "h8_dense"
check("a tagged run writes to FlowCF/<tag>/",
      evaluate.method_folder("flowcf", args) == "FlowCF/h8_dense")

print(f"\n{'ALL PASSED' if not FAILED else 'FAILED: ' + ', '.join(FAILED)}")
sys.exit(1 if FAILED else 0)
