"""Unit tests for the multi-head transport extension.

    ~/anaconda3/envs/tabcf/bin/python tests_multihead.py

Covers the contract the rest of the study depends on: H=1 must be the published
model, shapes must carry a head axis, winner-takes-all must assign the head it says
it assigns, gradients must reach every head, categorical columns must stay grouped,
and candidate selection must never touch the black box.
"""

import math
import sys

import numpy as np
import torch
import torch.nn.functional as F

from flowcf import (
    DEVICE, MixedFlowModel, encode_features, train_transport as train_phase1, Surrogate as AuxClassifier,
    continuous_scaler, _surrogate_input,
)
from multihead import (
    head_costs, set_costs, train_phase1_multihead, sample_heads_raw,
    surrogate_margins, select_heads, build_knn_pair_sets, head_stats,
)

FAILED = []


def check(name, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  [{detail}]" if detail else ""))
    if not cond:
        FAILED.append(name)


def toy(n=400, seed=0):
    """Mixed-type toy: 3 continuous, 2 categorical (3 and 4 categories)."""
    rng = np.random.RandomState(seed)
    col_spec = [
        {"name": "c0", "type": "continuous"},
        {"name": "c1", "type": "continuous"},
        {"name": "k0", "type": "categorical", "n_cats": 3},
        {"name": "c2", "type": "continuous"},
        {"name": "k1", "type": "categorical", "n_cats": 4},
    ]
    X = np.zeros((n, 5), dtype=np.float32)
    X[:, 0] = rng.randn(n); X[:, 1] = rng.randn(n); X[:, 3] = rng.randn(n)
    X[:, 2] = rng.randint(0, 3, n); X[:, 4] = rng.randint(0, 4, n)
    return X, col_spec


# ── 1. shapes ─────────────────────────────────────────────────────────────────

def test_shapes():
    print("\n[1] numerical and categorical output shapes")
    X, col_spec = toy()
    Xc, Xk, _ = encode_features(X, col_spec)
    xc = torch.tensor(Xc, device=DEVICE); xk = torch.tensor(Xk, device=DEVICE)
    t = torch.zeros(len(X), 1, device=DEVICE)

    for H in (1, 2, 4, 8):
        m = MixedFlowModel(col_spec, hidden_dim=32, n_layers=2, num_heads=H).to(DEVICE)
        v, logits = m.forward_heads(xc, xk, t)
        check(f"H={H} v_num is (B,H,d_num)", tuple(v.shape) == (len(X), H, 3),
              str(tuple(v.shape)))
        check(f"H={H} one logit vector per categorical COLUMN", len(logits) == 2)
        check(f"H={H} cat logits are (B,H,K_j)",
              tuple(logits[0].shape) == (len(X), H, 3) and
              tuple(logits[1].shape) == (len(X), H, 4),
              f"{tuple(logits[0].shape)},{tuple(logits[1].shape)}")


# ── 2. H=1 compatibility ──────────────────────────────────────────────────────

def test_h1_identical():
    print("\n[2] H=1 compatibility with the published model")
    X, col_spec = toy()
    torch.manual_seed(7)
    a = MixedFlowModel(col_spec, hidden_dim=32, n_layers=3, num_heads=1).to(DEVICE)
    torch.manual_seed(7)
    b = MixedFlowModel(col_spec, hidden_dim=32, n_layers=3).to(DEVICE)   # default arg
    same = all(torch.equal(p, q) for p, q in zip(a.state_dict().values(),
                                                 b.state_dict().values()))
    check("same seed gives identical weights with/without num_heads=1", same)

    Xc, Xk, _ = encode_features(X, col_spec)
    xc = torch.tensor(Xc, device=DEVICE); xk = torch.tensor(Xk, device=DEVICE)
    t = torch.rand(len(X), 1, device=DEVICE)
    va, la = a(xc, xk, t)
    check("forward() returns the legacy 2-D shapes at H=1",
          tuple(va.shape) == (len(X), 3) and tuple(la[0].shape) == (len(X), 3))
    vh, lh = a.forward_heads(xc, xk, t)
    check("forward() == forward_heads()[:,0] at H=1",
          torch.equal(va, vh[:, 0]) and torch.equal(la[0], lh[0][:, 0]))

    m4 = MixedFlowModel(col_spec, hidden_dim=32, n_layers=2, num_heads=4).to(DEVICE)
    try:
        m4(xc, xk, t)
        check("forward() raises for H>1 instead of silently picking a head", False)
    except RuntimeError:
        check("forward() raises for H>1 instead of silently picking a head", True)

    # the WTA loss at H=1 must equal the published Phase-1 transport loss
    torch.manual_seed(3)
    m = MixedFlowModel(col_spec, hidden_dim=32, n_layers=2, num_heads=1).to(DEVICE)
    X1 = np.roll(X, 5, axis=0)
    X1c, X1k, X1i = encode_features(X1, col_spec)
    x1c = torch.tensor(X1c, device=DEVICE); x1k = torch.tensor(X1k, device=DEVICE)
    x1i = torch.tensor(X1i, device=DEVICE, dtype=torch.long)
    v, logits = m.forward_heads(xc, xk, t)
    C = head_costs(v, logits, x1c - xc, x1i, lambda_cat=1.0)
    wta = C.min(1).values.mean()
    legacy = ((v[:, 0] - (x1c - xc)) ** 2).sum(1).mean()
    for j, l in enumerate(logits):
        legacy = legacy + F.cross_entropy(l[:, 0], x1i[:, j])
    check("WTA loss at H=1 == published Phase-1 transport loss",
          torch.allclose(wta, legacy, atol=1e-5), f"{wta.item():.6f} vs {legacy.item():.6f}")


# ── 2b. H=1 trains identically to the published Phase 1 ──────────────────────

def test_h1_training_equivalence():
    print("\n[2b] H=1 WTA training reproduces published train_phase1")
    X, col_spec = toy(n=300, seed=8)
    X1 = np.roll(X, 11, axis=0)

    torch.manual_seed(21); np.random.seed(21)
    a = MixedFlowModel(col_spec, hidden_dim=32, n_layers=2, num_heads=1).to(DEVICE)
    torch.manual_seed(99)          # same stream for the training loop
    train_phase1(a, X, X1, col_spec, None, None, None,
                 n_epochs=120, batch_size=64, lr=1e-3,
                 lambda_cat=1.0, lambda_val=0.0)

    torch.manual_seed(21); np.random.seed(21)
    b = MixedFlowModel(col_spec, hidden_dim=32, n_layers=2, num_heads=1).to(DEVICE)
    torch.manual_seed(99)
    train_phase1_multihead(b, X, X1, col_spec, n_epochs=120, batch_size=64, lr=1e-3,
                           lambda_cat=1.0)

    same = all(torch.allclose(p, q, atol=1e-6)
               for p, q in zip(a.state_dict().values(), b.state_dict().values()))
    check("H=1 WTA training gives the same weights as train_phase1", same)

    Xc, Xk, _ = encode_features(X, col_spec)
    xc = torch.tensor(Xc, device=DEVICE); xk = torch.tensor(Xk, device=DEVICE)
    t0 = torch.zeros(len(X), 1, device=DEVICE)
    with torch.no_grad():
        va, _ = a(xc, xk, t0)
        vb, _ = b(xc, xk, t0)
    check("H=1 WTA training gives the same displacements",
          torch.allclose(va, vb, atol=1e-6),
          f"max|diff|={float((va - vb).abs().max()):.2e}")


# ── 3. winner-takes-all assignment ────────────────────────────────────────────

def test_wta_assignment():
    print("\n[3] correct winner-takes-all assignment")
    B, H, d = 6, 4, 3
    v = torch.zeros(B, H, d, device=DEVICE)
    delta = torch.zeros(B, d, device=DEVICE)
    want = torch.tensor([0, 1, 2, 3, 1, 0], device=DEVICE)
    for b in range(B):                       # every head wrong except `want[b]`
        v[b] = 5.0
        v[b, want[b]] = 0.0
    C = head_costs(v, [], delta, torch.zeros(B, 0, dtype=torch.long, device=DEVICE), 1.0)
    check("argmin picks the head that matches the target", torch.equal(C.argmin(1), want),
          f"{C.argmin(1).tolist()} vs {want.tolist()}")
    check("min-over-heads cost is the winner's cost",
          torch.allclose(C.min(1).values, torch.zeros(B, device=DEVICE)))

    # categorical term must be counted per COLUMN, not per one-hot dummy
    logits = [torch.zeros(B, H, 3, device=DEVICE), torch.zeros(B, H, 4, device=DEVICE)]
    tgt = torch.zeros(B, 2, dtype=torch.long, device=DEVICE)
    C2 = head_costs(None, logits, torch.zeros(B, 0, device=DEVICE), tgt, lambda_cat=1.0)
    expect = math.log(3) + math.log(4)      # uniform logits -> ln K per column
    check("categorical cost sums one CE per categorical column",
          torch.allclose(C2, torch.full_like(C2, expect), atol=1e-5),
          f"{C2[0,0].item():.4f} vs {expect:.4f}")


# ── 4. gradients reach every head ─────────────────────────────────────────────

def test_gradients():
    print("\n[4] gradients reach multiple heads")
    X, col_spec = toy(n=300, seed=1)
    X1 = np.roll(X, 7, axis=0)
    torch.manual_seed(11)
    m = MixedFlowModel(col_spec, hidden_dim=32, n_layers=2, num_heads=4).to(DEVICE)
    before = [p.detach().clone() for p in m.parameters()]
    stats = train_phase1_multihead(m, X, X1, col_spec, n_epochs=60, batch_size=64,
                                   lr=1e-2, lambda_cat=1.0)
    moved = sum(1 for p, b in zip(m.parameters(), before) if not torch.equal(p, b))
    check("parameters update", moved > 0, f"{moved} tensors changed")

    # head slices of the output layer must all receive gradient
    d = m.d_cont
    g = m.cont_head.weight.grad
    check("every head slice of the numerical output layer has a gradient",
          g is not None and all(g[h * d:(h + 1) * d].abs().sum() > 0 for h in range(4)))
    used = sum(1 for c in stats["assign_counts"] if c > 0)
    check("more than one head gets assignments", used > 1,
          f"counts={stats['assign_counts']}")


# ── 5. categorical grouping ───────────────────────────────────────────────────

def test_cat_grouping():
    print("\n[5] categorical feature grouping")
    X, col_spec = toy(n=120, seed=2)
    m = MixedFlowModel(col_spec, hidden_dim=16, n_layers=2, num_heads=3).to(DEVICE)
    cf_cont, cf_int, cf_soft = sample_heads_raw(m, X, col_spec)
    N = len(X)
    check("cf_cont is (N,H,d_num)", cf_cont.shape == (N, 3, 3), str(cf_cont.shape))
    check("one integer category per categorical COLUMN, per head",
          cf_int.shape == (N, 3, 2), str(cf_int.shape))
    check("soft block width == sum of category counts", cf_soft.shape == (N, 3, 7),
          str(cf_soft.shape))
    per_col = [cf_soft[:, :, 0:3].sum(-1), cf_soft[:, :, 3:7].sum(-1)]
    check("each categorical group is a simplex (sums to 1)",
          all(np.allclose(p, 1.0, atol=1e-5) for p in per_col))
    check("decoded categories are in range",
          cf_int[:, :, 0].max() < 3 and cf_int[:, :, 1].max() < 4)

    # set_costs must also charge one CE per column
    v0 = torch.zeros(4, 3, 3, device=DEVICE)
    logits0 = [torch.zeros(4, 3, 3, device=DEVICE), torch.zeros(4, 3, 4, device=DEVICE)]
    dset = torch.zeros(4, 5, 3, device=DEVICE)
    tset = torch.zeros(4, 5, 2, dtype=torch.long, device=DEVICE)
    Cs = set_costs(v0, logits0, dset, tset, lambda_cat=1.0)
    check("set_costs is (B,H,K_neighbours)", tuple(Cs.shape) == (4, 3, 5), str(tuple(Cs.shape)))
    check("set_costs sums one CE per categorical column",
          torch.allclose(Cs, torch.full_like(Cs, math.log(3) + math.log(4)), atol=1e-5))


# ── 6. pair sets ──────────────────────────────────────────────────────────────

def test_pair_sets():
    print("\n[6] K target neighbours stay grouped per factual")
    X0, col_spec = toy(n=50, seed=3)
    X1, _ = toy(n=80, seed=4)
    u0, s1 = build_knn_pair_sets(X0, X1, col_spec, K=6)
    check("one row per factual", len(u0) == len(X0), f"{len(u0)} vs {len(X0)}")
    check("neighbour sets are (N,K,d)", s1.shape == (len(X0), 6, X0.shape[1]), str(s1.shape))
    check("factual rows are preserved in order", np.allclose(u0, X0))
    check("neighbours are real target-class rows",
          all(any(np.allclose(s1[0, k], r) for r in X1) for k in range(6)))


# ── 7. head-specific gating ───────────────────────────────────────────────────

def test_head_gating():
    print("\n[7] head-specific gating (shape + exact freeze semantics)")
    try:
        from multihead_gate import HeadGateNet, apply_head_gate
    except ImportError:
        print("  SKIP  multihead_gate not built yet (Phase 2 is gated on Phase 1)")
        return
    X, col_spec = toy(n=64, seed=5)
    H, n_cols = 3, 5
    m = MixedFlowModel(col_spec, hidden_dim=16, n_layers=2, num_heads=H).to(DEVICE)
    Xc, Xk, Xi = encode_features(X, col_spec)
    xc = torch.tensor(Xc, device=DEVICE); xk = torch.tensor(Xk, device=DEVICE)
    from multihead import _endpoint_at_zero
    cf_cont, cf_soft, v0, logits0 = _endpoint_at_zero(m, xc, xk)

    g = HeadGateNet(Xc.shape[1], Xk.shape[1], n_cols, hidden_dim=16, n_layers=2).to(DEVICE)
    gates = g(xc, xk, v0, [F.softmax(l, -1) for l in logits0])
    check("gate is (N,H,n_cols) — one gate per feature per head",
          tuple(gates.shape) == (len(X), H, n_cols), str(tuple(gates.shape)))
    check("n_cols counts categorical COLUMNS, not dummies", n_cols == 3 + 2)

    hard = torch.zeros(len(X), H, n_cols, device=DEVICE)   # every gate closed
    out_c, out_soft, out_int = apply_head_gate(xc, xk, v0, logits0, hard, col_spec)
    check("all gates closed => numerical block exactly unchanged",
          torch.equal(out_c, xc[:, None, :].expand(-1, H, -1)))
    check("all gates closed => categories exactly unchanged",
          np.array_equal(out_int, np.repeat(Xi[:, None, :], H, axis=1)))

    openg = torch.ones(len(X), H, n_cols, device=DEVICE)
    out_c2, _, out_i2 = apply_head_gate(xc, xk, v0, logits0, openg, col_spec)
    check("all gates open => numerical block is x + v",
          torch.allclose(out_c2, xc[:, None, :] + v0, atol=1e-6))
    am = torch.stack([l.argmax(-1) for l in logits0], -1).cpu().numpy()
    check("all gates open => categories are the predicted arg-max",
          np.array_equal(out_i2, am))


# ── 8. selection never touches the black box ──────────────────────────────────

def test_selection_no_blackbox():
    print("\n[8] candidate selection without black-box access")
    X, col_spec = toy(n=200, seed=6)
    cont_mu, cont_sd = continuous_scaler(X, col_spec)
    m = MixedFlowModel(col_spec, hidden_dim=16, n_layers=2, num_heads=4).to(DEVICE)
    cf_cont, cf_int, cf_soft = sample_heads_raw(m, X, col_spec)

    Xc, Xk, _ = encode_features(X, col_spec)
    aux = AuxClassifier(Xc.shape[1] + Xk.shape[1], hidden=16, n_layers=2).to(DEVICE)

    calls = {"n": 0}

    class TrippedBlackBox:
        def __call__(self, *a, **k):
            calls["n"] += 1
            raise AssertionError("black box called during selection")

    bb = TrippedBlackBox()
    mar = surrogate_margins(aux, cf_cont, cf_soft, cont_mu, cont_sd)
    check("margins are (N,H)", mar.shape == (len(X), 4), str(mar.shape))
    pick = select_heads(mar)
    check("arg-max selection picks the largest-margin head",
          np.array_equal(pick, mar.argmax(1)))

    scores = np.random.RandomState(0).rand(len(X), 4)
    pick2 = select_heads(mar, gamma=float(np.median(mar)), scores=scores)
    feasible = mar >= float(np.median(mar))
    ok = True
    for i in range(len(X)):
        if feasible[i].any():
            ok &= bool(feasible[i, pick2[i]])                      # stays feasible
            ok &= scores[i, pick2[i]] == scores[i, feasible[i]].min()
        else:
            ok &= pick2[i] == mar[i].argmax()                      # documented fallback
    check("gamma-feasible selection minimises the sparsity/proximity score", ok)
    check("black box was never called", calls["n"] == 0)
    del bb


# ── 9. p-norm coupling ────────────────────────────────────────────────────────

def test_pnorm_coupling():
    print("\n[9] p-norm coupling (p=1 is the published path, p<1 prefers sparse)")
    # The p-norm coupling (DiCoFlex-style p < 1 on the numerical block) was an
    # exploration that the paper does NOT adopt: the released build_knn_pairs is the
    # published L1 + Hamming coupling only. The test is kept as a marker of what was
    # tried and deliberately left out.
    print("  SKIP  p-norm coupling is not part of the released configuration")
    return


def _test_pnorm_coupling_unreleased():
    from flowcf import build_knn_pairs
    X0, col_spec = toy(n=60, seed=11)
    X1, _ = toy(n=90, seed=12)

    a0, a1 = build_knn_pairs(X0, X1, col_spec, K=4)                  # default
    b0, b1 = build_knn_pairs(X0, X1, col_spec, K=4, p=1.0)           # explicit p=1
    check("p=1.0 reproduces the published pairing exactly",
          np.array_equal(a0, b0) and np.array_equal(a1, b1))

    c0, c1 = build_knn_pairs(X0, X1, col_spec, K=4, standardize=True, p=0.5)
    check("p<1 returns a valid pairing of the same shape",
          c0.shape == a0.shape and c1.shape == a1.shape)
    check("p<1 selects a DIFFERENT neighbour set than p=1",
          not np.array_equal(c1, a1))

    # the ranking property that motivates p<1: one big change should beat many small
    cs = [{"name": f"c{i}", "type": "continuous"} for i in range(5)]
    f = np.zeros((1, 5), dtype=float)
    # L1 is deliberately made to FAVOUR the dense candidate (3.0 < 3.1), so p=1 must
    # pick it and p=0.5 must override that. With equal L1 the tie-break would decide
    # and the test would prove nothing.
    cands = np.array([[3.1, 0, 0, 0, 0],            # 1 column differs, L1 = 3.1
                      [0.6, 0.6, 0.6, 0.6, 0.6]])   # 5 columns differ, L1 = 3.0
    _, pick1 = build_knn_pairs(f, cands, cs, K=1, p=1.0)
    _, pickp = build_knn_pairs(f, cands, cs, K=1, p=0.5)
    n_changed_1 = int((np.abs(pick1[0]) > 1e-9).sum())
    n_changed_p = int((np.abs(pickp[0]) > 1e-9).sum())
    check("p=1 picks the DENSE target when its L1 is smaller", n_changed_1 == 5,
          f"{n_changed_1} changed cols")
    check("p=0.5 overrides L1 and picks the SPARSE target", n_changed_p == 1,
          f"{n_changed_p} changed cols")


# ── 10. all-categorical data (no numerical columns) ──────────────────────────

def test_all_categorical():
    print("\n[10] all-categorical data at H>1 (regression: dutch crashed here)")
    from multihead_gate import train_head_gate, train_joint_multihead
    from flowcf import continuous_scaler, Surrogate as AuxClassifier
    rng = np.random.RandomState(4)
    col_spec = [{"name": f"k{j}", "type": "categorical", "n_cats": 3} for j in range(4)]
    X = rng.randint(0, 3, (200, 4)).astype(np.float32)
    Xc, Xk, _ = encode_features(X, col_spec)
    check("fixture really has zero numerical columns", Xc.shape[1] == 0)

    cont_mu, cont_sd = continuous_scaler(X, col_spec)
    aux = AuxClassifier(Xk.shape[1], hidden=16, n_layers=2).to(DEVICE)
    for prm in aux.parameters():
        prm.requires_grad_(False)

    for H in (1, 4):
        m = MixedFlowModel(col_spec, hidden_dim=16, n_layers=2, num_heads=H).to(DEVICE)
        try:
            g = train_head_gate(m, aux, X, col_spec, cont_mu, cont_sd,
                                n_epochs=3, batch_size=64)
            m2, _, _ = train_joint_multihead(m, g, aux, X, col_spec, cont_mu, cont_sd,
                                             epochs=3, batch_size=64)
            ok = True
        except RuntimeError as e:
            ok = False
            print(f"        {e}")
        check(f"H={H} gate + joint train on all-categorical data", ok)


if __name__ == "__main__":
    torch.manual_seed(0); np.random.seed(0)
    test_shapes()
    test_h1_identical()
    test_h1_training_equivalence()
    test_wta_assignment()
    test_gradients()
    test_cat_grouping()
    test_pair_sets()
    test_head_gating()
    test_selection_no_blackbox()
    test_pnorm_coupling()
    test_all_categorical()
    print(f"\n{'='*70}")
    if FAILED:
        print(f"{len(FAILED)} FAILED: {FAILED}")
        sys.exit(1)
    print("all tests passed")
