"""Multi-head (winner-takes-all) transport for FlowCF.

FlowCF pairs each factual x0 with K black-box-valid neighbours x1 and regresses ONE
displacement on all of them. Where those K targets disagree, an L2/CE regression is
pulled toward their conditional mean, and the mean of several valid directions need
not itself be valid (Phase 0 measured that directly: the K-neighbour barycentre loses
21 points of black-box validity on Bank, 8 on Adult).

This module trains H DETERMINISTIC hypotheses instead. No latent noise, no sampling,
no conditional generative flow: `MixedFlowModel(num_heads=H)` emits H output slices
from one shared backbone evaluation, and a winner-takes-all objective lets each pair
be explained by whichever head already fits it best, so heads specialise on different
target directions rather than averaging them.

    L_transport = mean_b min_h C_h(b),
    C_h = ||v_h - (x1_num - x0_num)||^2 + lambda_cat * sum_j CE(mu_h_j, x1_cat_j)

Everything else in the pipeline is untouched: the gate, the exact binarisation, the
one-forward-pass inference and the no-black-box-query-at-inference property all still
hold, and H=1 reproduces published FlowCF exactly.
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from flowcf import (
    DEVICE,
    MixedFlowModel,
    encode_features,
    _surrogate_input,
    _to_tensor,
    _to_long,
    build_knn_pairs,
)


# ── pairing: keep each factual's K targets together ───────────────────────────

def build_knn_pair_sets(X0_raw, X1_raw, col_spec, K=10):
    """(X0_unique (N,d), X1_sets (N,K,d)) from the existing KNN coupling.

    build_knn_pairs expands row-major -- factual i occupies rows [i*K, (i+1)*K) -- so
    the neighbour SET is just a reshape of the same pairing the published method uses.
    No new coupling is introduced here.
    """
    X0_pairs, X1_pairs = build_knn_pairs(X0_raw, X1_raw, col_spec, K=K)
    N = len(X0_pairs) // K
    X0_sets = X0_pairs.reshape(N, K, -1)
    X1_sets = X1_pairs.reshape(N, K, -1)
    # every row of a block is the same factual; assert cheaply on a sample
    if N and not np.allclose(X0_sets[0], X0_sets[0][0]):
        raise RuntimeError("build_knn_pairs no longer expands row-major; "
                           "build_knn_pair_sets needs updating")
    return X0_sets[:, 0, :], X1_sets


# ── per-head transport cost ───────────────────────────────────────────────────

def head_costs(v, logits, delta, tgt_int, lambda_cat, cont_sd=None):
    """C[b, h] = ||v_h - delta||^2 + lambda_cat * sum_j CE(logits_h_j, tgt_j).

    v        (B, H, d_cont) or None
    logits   list of (B, H, K_j)
    delta    (B, d_cont)          target numerical displacement x1_num - x0_num
    tgt_int  (B, n_cat)           target categories

    Same terms and same scale as the single-head Phase-1 loss (squared error summed
    over numerical columns, cross-entropy summed over categorical COLUMNS), so H=1
    reproduces it exactly.
    """
    if v is not None:
        B, H = v.shape[0], v.shape[1]
        err = v - delta[:, None, :]
        if cont_sd is not None:
            # STANDARDISED transport cost. The published form sums SQUARED RAW-UNIT
            # errors, so its magnitude is set by the dataset's feature scale: measured
            # at 8.7e3 on adult and 5.6e9 on Credit default, which is 99.5-100% of the
            # Step-1 loss on every dataset. lambda_cat and lambda_val are therefore
            # inert in the published method. Dividing by the per-column sd puts the
            # term in std units (O(d_cont)) so the other two weights actually bite.
            err = err / cont_sd
        C = (err ** 2).sum(-1)
    else:
        B, H = logits[0].shape[0], logits[0].shape[1]
        C = torch.zeros(B, H, device=logits[0].device)
    for j, l in enumerate(logits):
        K = l.shape[-1]
        ce = F.cross_entropy(l.reshape(B * H, K),
                             tgt_int[:, j].repeat_interleave(H),
                             reduction="none").view(B, H)
        C = C + lambda_cat * ce
    return C


def _endpoint_at_zero(model, x0c, x0k):
    """All heads' one-step endpoints at t=0: (cf_cont (B,H,dc), cf_soft (B,H,sumK))."""
    t0 = torch.zeros(len(x0c), 1, device=x0c.device)
    v0, logits0 = model.forward_heads(x0c, x0k, t0)
    cf_cont = (x0c[:, None, :] + v0) if v0 is not None else x0c[:, None, :].expand(
        -1, model.num_heads, -1)
    cf_soft = (torch.cat([F.softmax(l, dim=-1) for l in logits0], dim=-1)
               if logits0 else torch.zeros(len(x0c), model.num_heads, 0, device=x0c.device))
    return cf_cont, cf_soft, v0, logits0


def _surrogate_logit_heads(aux, cf_cont, cf_soft, cont_mu, cont_sd):
    """Surrogate logit of every head's endpoint: (B, H)."""
    B, H = cf_cont.shape[0], cf_cont.shape[1]
    sin = _surrogate_input(cf_cont.reshape(B * H, -1), cf_soft.reshape(B * H, -1),
                           cont_mu, cont_sd)
    pr = aux(sin).view(B, H)
    return torch.log(pr + 1e-8) - torch.log(1 - pr + 1e-8)


# ── set matching (uses all K neighbours of a factual at once) ─────────────────

def set_costs(v0, logits0, delta_set, tgt_set_int, lambda_cat):
    """C[b, h, k] between head h and the b-th factual's k-th target neighbour.

    delta_set    (B, K, d_cont)
    tgt_set_int  (B, K, n_cat)
    """
    if v0 is not None:
        B, H = v0.shape[0], v0.shape[1]
        C = ((v0[:, :, None, :] - delta_set[:, None, :, :]) ** 2).sum(-1)
    else:
        B, H = logits0[0].shape[0], logits0[0].shape[1]
        C = torch.zeros(B, H, tgt_set_int.shape[1], device=tgt_set_int.device)
    for j, l in enumerate(logits0):
        lsm = F.log_softmax(l, dim=-1)                            # (B,H,K_j)
        idx = tgt_set_int[:, None, :, j].expand(-1, H, -1)        # (B,H,K_nb)
        C = C - lambda_cat * torch.gather(lsm, 2, idx)
    return C


# ── head utilisation / collapse statistics ────────────────────────────────────

@torch.no_grad()
def head_stats(model, X0_raw, col_spec, cont_sd=None, assign_counts=None):
    """Collapse diagnostics: utilisation, entropy, and how far apart the heads are."""
    H = model.num_heads
    X0c, X0k_oh, _ = encode_features(X0_raw, col_spec)
    x0c, x0k = _to_tensor(X0c, X0k_oh)
    cf_cont, cf_soft, _, logits0 = _endpoint_at_zero(model, x0c, x0k)

    out = {"H": H}
    if assign_counts is not None:
        frac = np.asarray(assign_counts, float)
        frac = frac / max(frac.sum(), 1)
        ent = -(frac * np.log(frac + 1e-12)).sum()
        out.update({
            "head_usage": [round(float(f), 4) for f in frac],
            "usage_entropy_norm": float(ent / math.log(H)) if H > 1 else 1.0,
            "usage_perplexity": float(np.exp(ent)),
            "heads_used_1pct": int((frac > 0.01).sum()),
        })

    if H > 1:
        # pairwise numerical distance in std units
        if cf_cont.shape[-1] > 0:
            sd = (cont_sd if cont_sd is not None
                  else torch.ones(cf_cont.shape[-1], device=cf_cont.device))
            z = cf_cont / sd
            d = torch.cdist(z, z)                                     # (N,H,H)
            iu = torch.triu_indices(H, H, offset=1)
            out["pairwise_num_dist"] = float(d[:, iu[0], iu[1]].mean())
        else:
            out["pairwise_num_dist"] = float("nan")
        # pairwise categorical disagreement (fraction of columns whose arg-max differs)
        if logits0:
            am = torch.stack([l.argmax(-1) for l in logits0], -1)      # (N,H,n_cat)
            iu = torch.triu_indices(H, H, offset=1)
            out["pairwise_cat_hamming"] = float(
                (am[:, iu[0], :] != am[:, iu[1], :]).float().mean())
        else:
            out["pairwise_cat_hamming"] = float("nan")
        # heads that are literally duplicates on this data
        flat = torch.cat([cf_cont.reshape(len(x0c), H, -1),
                          cf_soft.reshape(len(x0c), H, -1)], dim=-1)
        iu = torch.triu_indices(H, H, offset=1)
        dup = (torch.cdist(flat, flat)[:, iu[0], iu[1]] < 1e-4).float().mean()
        out["pairwise_duplicate_frac"] = float(dup)
    return out


# ── training: Phase 1 with winner-takes-all over heads ────────────────────────

def train_phase1_multihead(
    model: MixedFlowModel,
    X0_pairs_raw: np.ndarray, X1_pairs_raw: np.ndarray,
    col_spec: list,
    n_epochs: int, batch_size: int, lr: float, lambda_cat: float,
    aux=None, cont_mu=None, cont_sd=None,
    lambda_val: float = 0.0, tau_conf: float = 0.85,
    val_mode: str = "assigned",
    lam_balance: float = 0.0, balance_tau: float = 1.0,
    lam_set: float = 0.0, eta_anchor: float = 1.0,
    pair_sets: "tuple | None" = None,
    norm_transport: bool = False,
    seed: "int | None" = None,
) -> dict:
    """Winner-takes-all Phase 1.

    val_mode
      "assigned" (variant A) — the validity hinge is applied only to the head the
                  transport loss assigned to that pair. Faithful to WTA: a head is
                  only asked to be valid on the pairs it actually claims.
      "all"      (variant B) — mean hinge over every head. Pushes all candidates to be
                  valid, but a head with few assignments is barely anchored by the
                  transport term, so it is freer to chase surrogate-specific regions.

    lam_balance  weight on KL(mean_b softmax(-C_b/tau) || Uniform(H)). Off by default;
                 turn on only if the utilisation stats show collapse.
    lam_set      weight on the symmetric set loss over the factual's K neighbours
                 (needs `pair_sets`), L_cover + eta_anchor * L_anchor.

    Returns a stats dict (per-head assignment counts, loss traces).
    """
    if val_mode not in ("assigned", "all"):
        raise ValueError(f"val_mode must be 'assigned' or 'all', got {val_mode!r}")
    if lam_set > 0 and pair_sets is None:
        raise ValueError("lam_set > 0 requires pair_sets=(X0_sets, X1_sets)")

    H = model.num_heads
    X0c, X0k_oh, _ = encode_features(X0_pairs_raw, col_spec)
    X1c, X1k_oh, X1k_int = encode_features(X1_pairs_raw, col_spec)
    x0c_t, x0k_t, x1c_t, x1k_t = _to_tensor(X0c, X0k_oh, X1c, X1k_oh)
    x1k_int_t, = _to_long(X1k_int)

    # optional neighbour sets for the set-matching loss
    set_x0c = set_x0k = set_dc = set_ti = None
    if pair_sets is not None:
        X0_sets, X1_sets = pair_sets
        S0c, S0k, _ = encode_features(X0_sets, col_spec)
        N, Knb, d = X1_sets.shape
        F1c, _, F1i = encode_features(X1_sets.reshape(N * Knb, d), col_spec)
        set_x0c, set_x0k = _to_tensor(S0c, S0k)
        set_dc = (torch.tensor(F1c, device=DEVICE).view(N, Knb, -1) - set_x0c[:, None, :]
                  if F1c.shape[1] else torch.zeros(N, Knb, 0, device=DEVICE))
        set_ti = torch.tensor(F1i, device=DEVICE, dtype=torch.long).view(N, Knb, -1)

    use_guidance = aux is not None and lambda_val > 0.0
    tau_logit = math.log(tau_conf / (1.0 - tau_conf))

    opt = torch.optim.Adam(model.parameters(), lr=lr)
    counts = np.zeros(H, dtype=np.int64)
    trace = []

    for epoch in tqdm(range(n_epochs), desc=f"Phase 1 (WTA, H={H})", ncols=80, leave=True):
        model.train()
        idx = torch.randperm(len(x0c_t), device=DEVICE)[:batch_size]
        b0c, b0k = x0c_t[idx], x0k_t[idx]
        b1c, b1k = x1c_t[idx], x1k_t[idx]
        b1k_int = x1k_int_t[idx]

        t = torch.rand(len(idx), 1, device=DEVICE)
        xtc = (1 - t) * b0c + t * b1c
        xtk = (1 - t) * b0k + t * b1k

        v, logits = model.forward_heads(xtc, xtk, t)
        delta = (b1c - b0c) if v is not None else torch.zeros(len(idx), 0, device=DEVICE)
        C = head_costs(v, logits, delta, b1k_int, lambda_cat,
                       cont_sd=cont_sd if norm_transport else None)     # (B,H)

        assign = C.argmin(dim=1)
        loss_tr = C.gather(1, assign[:, None]).squeeze(1).mean()     # min over heads
        loss = loss_tr

        loss_val = torch.zeros((), device=DEVICE)
        if use_guidance:
            cf_cont, cf_soft, _, _ = _endpoint_at_zero(model, b0c, b0k)
            lg = _surrogate_logit_heads(aux, cf_cont, cf_soft, cont_mu, cont_sd)
            hinge = F.relu(tau_logit - lg)                            # (B,H)
            loss_val = (hinge.gather(1, assign[:, None]).squeeze(1).mean()
                        if val_mode == "assigned" else hinge.mean())
            loss = loss + lambda_val * loss_val

        loss_bal = torch.zeros((), device=DEVICE)
        if lam_balance > 0 and H > 1:
            q = F.softmax(-C / balance_tau, dim=1)
            p = q.mean(0)
            loss_bal = (p * (torch.log(p + 1e-8) - math.log(1.0 / H))).sum()
            loss = loss + lam_balance * loss_bal

        loss_set = torch.zeros((), device=DEVICE)
        if lam_set > 0:
            si = torch.randperm(len(set_x0c), device=DEVICE)[:batch_size]
            _, _, v0s, logits0s = _endpoint_at_zero(model, set_x0c[si], set_x0k[si])
            Cs = set_costs(v0s, logits0s, set_dc[si], set_ti[si], lambda_cat)
            L_cover = Cs.min(dim=1).values.mean()      # every target covered by some head
            L_anchor = Cs.min(dim=2).values.mean()     # every head near some real target
            loss_set = L_cover + eta_anchor * L_anchor
            loss = loss + lam_set * loss_set

        opt.zero_grad(); loss.backward(); opt.step()

        counts += np.bincount(assign.detach().cpu().numpy(), minlength=H)
        if epoch % 50 == 0 or epoch == n_epochs - 1:
            trace.append({"epoch": epoch, "loss": float(loss.detach()),
                          "transport": float(loss_tr.detach()),
                          "val": float(loss_val.detach()),
                          "balance": float(loss_bal.detach()),
                          "set": float(loss_set.detach())})

    model.eval()
    return {"assign_counts": counts.tolist(), "trace": trace,
            "val_mode": val_mode, "lam_balance": lam_balance, "lam_set": lam_set}


# ── inference: all heads, then pick one WITHOUT the black box ────────────────

@torch.no_grad()
def sample_heads_raw(model: MixedFlowModel, X0_raw: np.ndarray, col_spec: list):
    """Raw (ungated) transport for every head.

    Returns cf_cont (N,H,d_cont), cf_cat_int (N,H,n_cat), cf_soft (N,H,sum K_j).
    """
    model.eval()
    X0c, X0k_oh, X0k_int = encode_features(X0_raw, col_spec)
    x0c, x0k = _to_tensor(X0c, X0k_oh)
    cf_cont, cf_soft, _, logits0 = _endpoint_at_zero(model, x0c, x0k)
    if logits0:
        cf_int = torch.stack([l.argmax(-1) for l in logits0], -1).cpu().numpy()
    else:
        cf_int = np.zeros((len(X0_raw), model.num_heads, 0), dtype=int)
    return cf_cont.cpu().numpy(), cf_int, cf_soft.cpu().numpy()


@torch.no_grad()
def surrogate_margins(aux, cf_cont, cf_soft, cont_mu, cont_sd):
    """(N,H) surrogate target-class logit margin. Black box never called."""
    cc = torch.as_tensor(cf_cont, dtype=torch.float32, device=DEVICE)
    cs = torch.as_tensor(cf_soft, dtype=torch.float32, device=DEVICE)
    return _surrogate_logit_heads(aux, cc, cs, cont_mu, cont_sd).cpu().numpy()


def select_heads(margins, gamma=None, scores=None):
    """Pick one head per instance using only the surrogate.

    margins  (N,H) surrogate logit margins
    gamma    feasibility threshold on the margin; None => pure arg-max margin
    scores   (N,H) tie-break cost (lambda_s*sparsity + lambda_p*proximity), minimised
             among feasible candidates

    Falls back to the largest-margin candidate when nothing clears gamma.
    """
    margins = np.asarray(margins)
    if gamma is None or scores is None:
        return margins.argmax(axis=1)
    feasible = margins >= gamma
    penal = np.where(feasible, scores, np.inf)
    pick = penal.argmin(axis=1)
    none_ok = ~feasible.any(axis=1)
    pick[none_ok] = margins[none_ok].argmax(axis=1)
    return pick
