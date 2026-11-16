"""Checks for the NICE baseline, against the paper and the harness contract.

    python tests_nice.py

Needs no data, black box or training. Test [1] replays the worked example in Figure 2
of the paper; [2] and [3] pin Eq. 3 and Eq. 1; [4] pins y_n == f(x_n) from Algorithm 1.
The rest cover what this repo adds around upstream's code.
"""

import argparse
import io
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import OrdinalEncoder

from baselines.flowcf.sample import _encode_raw
from baselines.nice.sample import (
    TARGET_INDEX, decode_cfs, explain_all, load_nice, surrogate_predict_fn,
)
from flowcf import (
    DEVICE, Surrogate, _surrogate_input, continuous_scaler, encode_features,
)

FAILED = []


def check(name, cond, detail=""):
    print(f"  [{'ok' if cond else 'FAIL'}] {name}" + (f"  {detail}" if detail else ""))
    if not cond:
        FAILED.append(name)


def two_col(p):
    p = np.asarray(p, dtype=float)
    return np.stack([1.0 - p, p], axis=1)


NICE = load_nice()
TARGET = [TARGET_INDEX]

print("[1] Figure 2 of the paper: f(x) values, three differing features")
# Black squares in the figure are the shared features (positions 1, 4, 6); positions
# 2, 3 and 5 differ. The paper's f runs from x0 = .55 to xn = -.32, so "target" here
# means f < 0. The bold rows are x5 in iteration 1, then x3 in iteration 2 (the text
# below the figure says x2, but the figure's bold row and its -.05 are x3).
X0 = np.array([[5., 1., 2., 7., 3., 9.]])
XN = np.array([[5., 8., 6., 7., 4., 9.]])
F_VALUES = {(): .55, (1,): .41, (2,): .42, (4,): .28,
            (1, 2): .30, (1, 4): .15, (2, 4): -.05, (1, 2, 4): -.32}


def fig2_predict(X):
    s = [F_VALUES[tuple(j for j in (1, 2, 4) if r[j] == XN[0, j])] for r in X]
    return two_col((1.0 - np.array(s, dtype=float)) / 2.0)


fig2 = NICE(predict_fn=fig2_predict, X_train=np.vstack([X0, XN]), cat_feat=[],
            num_feat=list(range(6)), y_train=np.array([0, 1]), optimization="sparsity",
            justified_cf=True, distance_metric="HEOM", num_normalization="minmax")
cf = fig2.explain(X0.copy(), target_class=TARGET)
check("stops after x5 then x3, as in the figure",
      np.array_equal(cf, [[5., 1., 6., 7., 4., 9.]]), str(cf))
check("the feature not needed stays exactly at its factual value", cf[0, 1] == X0[0, 1])

print("[2] Eq. 2 vs Eq. 3: score gain vs score gain per unit distance")
# Changing feature 0 gains most (.4) but costs distance 1.0; feature 1 gains .3 for .1.
PROX_X = np.array([[0., 0.]])
PROX_N = np.array([[10., 1.]])
PROX_P = {(): .3, (0,): .7, (1,): .6, (0, 1): .9}


def prox_predict(X):
    return two_col([PROX_P[tuple(j for j in (0, 1) if r[j] == PROX_N[0, j])] for r in X])


prox_train = np.array([[0., 0.], [10., 1.], [0., 10.]])
for opt, want in (("sparsity", [[10., 0.]]), ("proximity", [[0., 1.]])):
    e = NICE(predict_fn=prox_predict, X_train=prox_train.copy(), cat_feat=[], num_feat=[0, 1],
             y_train=np.array([0, 1, 0]), optimization=opt, justified_cf=True,
             distance_metric="HEOM", num_normalization="minmax")
    got = e.explain(PROX_X.copy(), target_class=TARGET)
    check(f"NICE({opt}) picks the feature its reward prefers", np.array_equal(got, want), str(got))

print("[3] Eq. 1: HEOM is |a-b|/range plus 0/1 per categorical, summed")
heom = NICE(predict_fn=lambda X: two_col(np.full(len(X), .2)),
            X_train=np.array([[0., 1.], [10., 2.]]), cat_feat=[1], num_feat=[0],
            y_train=np.array([0, 0]), optimization="none", justified_cf=True,
            distance_metric="HEOM", num_normalization="minmax")
d = heom.distance_metric.measure(np.array([[0., 1.]]), np.array([[5., 2.]]))
check("0.5 numerical + 1 categorical", np.isclose(d[0], 1.5), str(d))

print("[4] Algorithm 1: x_n must be correctly classified (y_n == f(x_n))")
just_train = np.array([[1., 0.], [5., 0.], [0., 0.]])     # first row: predicted 1, truly 0
for justified, want in ((True, [[5., 0.]]), (False, [[1., 0.]])):
    e = NICE(predict_fn=lambda X: two_col((X[:, 0] > .5).astype(float)),
             X_train=just_train.copy(), cat_feat=[], num_feat=[0, 1],
             y_train=np.array([0, 1, 0]), optimization="none", justified_cf=justified,
             distance_metric="HEOM", num_normalization="minmax")
    got = e.explain(np.array([[0., 0.]]), target_class=TARGET)
    check(f"justified_cf={justified}", np.array_equal(got, want), str(got))

print("[5] explain_all: nearest neighbour identical to the factual")
same = NICE(predict_fn=lambda X: two_col(np.full(len(X), .9)),
            X_train=np.array([[1., 2.], [3., 4.]]), cat_feat=[], num_feat=[0, 1],
            y_train=np.array([1, 1]), optimization="sparsity", justified_cf=True,
            distance_metric="HEOM", num_normalization="minmax")
out, n_same = explain_all(same, np.array([[1., 2.], [1., 3.]]))
check("identical row comes back unchanged and is counted",
      np.array_equal(out[0], [1., 2.]) and n_same == 1, f"n_same={n_same}")
check("the other row is still explained", out.shape == (2, 2) and not np.array_equal(out[1], [1., 3.]))

print("[6] decode_cfs: exact round trip through the CSVs the evaluator reads")
val = 0.1 + 0.2                                           # not representable in float32
train = pd.DataFrame({"a": [val, 5.0], "b": [" x", " y"]})
enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
enc.fit(train[["b"]].astype(str))
fact = pd.DataFrame({"a": [val, 7.25], "b": [" x", " unseen"]})
x0 = _encode_raw(fact, ["a", "b"], ["a"], ["b"], enc)
x_cf = x0.copy()
x_cf[0, 1] = 1.0                                          # row 0: category changes
x_cf[1, 0] = 5.0                                          # row 1: number changes
dec = decode_cfs(x_cf, x0, fact, ["a", "b"], ["a"], ["b"], enc)
rt_cf = pd.read_csv(io.StringIO(dec.to_csv(index=False)))
rt_x = pd.read_csv(io.StringIO(fact.to_csv(index=False)))
check("an untouched float is exactly equal after the CSV round trip", rt_cf.loc[0, "a"] == rt_x.loc[0, "a"])
check("a changed category decodes to its string", rt_cf.loc[0, "b"] == " y", repr(rt_cf.loc[0, "b"]))
check("a copied number is kept", rt_cf.loc[1, "a"] == 5.0)
check("an unseen category left alone keeps the factual's string",
      rt_cf.loc[1, "b"] == rt_x.loc[1, "b"], repr(rt_cf.loc[1, "b"]))

print("[7] surrogate_predict_fn matches the surrogate called directly")
spec = [{"name": "a", "type": "continuous"}, {"name": "b", "type": "categorical", "n_cats": 3}]
x = np.array([[.5, 0.], [1.5, 2.], [2.5, 1.]])
mu, sd = continuous_scaler(x, spec)
aux = Surrogate(4, hidden=8, n_layers=2).to(DEVICE).eval()
got = surrogate_predict_fn(aux, spec, mu, sd, chunk=2)(x)
c, k, _ = encode_features(x, spec)
with torch.no_grad():
    want = aux(_surrogate_input(torch.as_tensor(c, dtype=torch.float32, device=DEVICE),
                                torch.as_tensor(k, dtype=torch.float32, device=DEVICE),
                                mu, sd)).cpu().numpy()
check("two columns, in class order", got.shape == (3, 2) and np.allclose(got[:, 1], want))
check("columns sum to one", np.allclose(got.sum(1), 1.0))

print("[7b] blackbox_predict_fn gives NICE probabilities that match the harness rule")
from baselines.nice.sample import blackbox_predict_fn


class _TwoSigmoids:            # the harness black box: one sigmoid per output, not a softmax
    def get_output(self, df):
        return np.array([[0.30, 0.40], [0.70, 0.60], [0.20, 0.55]])


bb = blackbox_predict_fn(_TwoSigmoids(), ["a", "b"], ["a"], ["b"],
                         type("E", (), {"categories_": [np.array([" x", " y", " z"])]})())(
    np.array([[0.5, 0.], [1.5, 2.], [2.5, 1.]]))
check("rows sum to one", np.allclose(bb.sum(1), 1.0))
check("argmax == (target output > 0.5), unlike the raw pair",
      np.array_equal(bb.argmax(1), np.array([0, 1, 1])) and
      not np.array_equal(np.array([[0.30, 0.40], [0.70, 0.60], [0.20, 0.55]]).argmax(1), np.array([0, 1, 1])))

print("[8] harness wiring")
import evaluate
import main as entry
import run_benchmark

argv, sys.argv = sys.argv, ["tests_nice.py", "--method", "nice", "--mode", "sample"]
args = entry.get_args()
sys.argv = argv
check("default is NICE as published (black-box scores, NICE(spars))",
      args.nice_optimization == "sparsity" and args.nice_scorer == "blackbox")
check("sample mode resolves to the wrapper",
      entry.execute_function("nice", "sample").__module__ == "baselines.nice.sample")
check("evaluate mode resolves", callable(entry.execute_function("nice", "evaluate")))
check("run_benchmark knows the method", run_benchmark.METHOD_FOLDERS.get("nice") == "NICE")
check("NICE is in the default benchmark", "nice" in run_benchmark.DEFAULT_ORDER)
check("published NICE writes to NICE/", evaluate.method_folder("nice", args) == "NICE")
args.nice_scorer = "surrogate"
check("label-only NICE writes to NICE/sparsity_surrogate/",
      evaluate.method_folder("nice", args) == "NICE/sparsity_surrogate")
check("run_benchmark resolves the same folders as main.py",
      evaluate.method_folder("nice", run_benchmark._method_args(
          argparse.Namespace(nice_scorer=None, nice_optimization=None))) == "NICE")

print(f"\n{'ALL PASSED' if not FAILED else 'FAILED: ' + ', '.join(FAILED)}")
sys.exit(1 if FAILED else 0)
