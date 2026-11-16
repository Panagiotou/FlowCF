"""Phase 2: one exact sparse gate per transport hypothesis.

Different target directions need different features, so each head gets its own gate.
The gate network is SHARED (not H separate gates) and conditioned on both the factual
and the displacement that head proposes:

    delta_h = F_h(x) - x
    g_h     = G(x, delta_h)          ->  g : (batch, H, n_cols)

FlowCF's exact binarisation semantics carry over unchanged: a closed gate leaves the
feature at exactly its factual value, an open categorical gate takes the arg-max of the
predicted endpoint, one gate per categorical COLUMN (never per one-hot dummy), and
immutable columns are hard-masked closed in training and inference alike.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from flowcf import DEVICE, _col_indices


class HeadGateNet(nn.Module):
    """g(x, delta_h) in [0,1]^n_cols, evaluated for all H heads in one batched call.

    n_cols = (# continuous features) + (# categorical COLUMNS).
    """

    def __init__(self, d_cont: int, d_cat_oh: int, n_cols: int,
                 hidden_dim: int = 128, n_layers: int = 3):
        super().__init__()
        self.d_cont, self.d_cat_oh, self.n_cols = d_cont, d_cat_oh, n_cols
        in_dim = 2 * (d_cont + d_cat_oh)          # [x | delta], both blocks
        layers: list[nn.Module] = [nn.Linear(in_dim, hidden_dim), nn.SiLU()]
        for _ in range(n_layers - 1):
            layers += [nn.Linear(hidden_dim, hidden_dim), nn.SiLU()]
        layers.append(nn.Linear(hidden_dim, n_cols))
        self.net = nn.Sequential(*layers)

    def forward(self, x_cont, x_cat_oh, v, probs):
        """x_cont (B,dc), x_cat_oh (B,doh), v (B,H,dc) or None, probs list of (B,H,K_j).

        Returns gate LOGITS (B, H, n_cols); the caller applies sigmoid/temperature, so
        this matches GateNetMixed's contract.
        """
        H = (v.shape[1] if v is not None else probs[0].shape[1])
        B = x_cont.shape[0] if self.d_cont else x_cat_oh.shape[0]

        xc = x_cont[:, None, :].expand(B, H, self.d_cont)
        xk = x_cat_oh[:, None, :].expand(B, H, self.d_cat_oh)
        dc = v if v is not None else torch.zeros(B, H, 0, device=xk.device)
        if probs:
            cat_pred = torch.cat(list(probs), dim=-1)                 # (B,H,sum K)
            dk = cat_pred - xk                                        # displacement in simplex
        else:
            dk = torch.zeros(B, H, 0, device=xc.device)

        inp = torch.cat([p for p in (xc, xk, dc, dk) if p.shape[-1] > 0], dim=-1)
        return self.net(inp.reshape(B * H, -1)).view(B, H, self.n_cols)


def apply_head_gate(x0c, x0k, v, logits, gates, col_spec, hard=None,
                    immutable_mask=None):
    """Compose each head's gated counterfactual.

    gates (B,H,n_cols) are gate VALUES in [0,1] (already sigmoid'd), or exact 0/1.
    `hard` forces the inference semantics; by default it is inferred from whether the
    gates are already binary.

    Returns (cf_cont (B,H,dc) tensor, cf_soft (B,H,sumK) tensor, cf_int (B,H,ncat) np).
    """
    B, H = gates.shape[0], gates.shape[1]
    cont_idx, cat_specs = _col_indices(col_spec)
    n_cont, n_catcols = len(cont_idx), len(cat_specs)

    if immutable_mask is not None:
        keep = torch.tensor(1.0 - np.asarray(immutable_mask, np.float32),
                            device=gates.device)
        gates = gates * keep
    if hard is None:
        hard = bool(((gates == 0) | (gates == 1)).all())

    gc, gk = gates[:, :, :n_cont], gates[:, :, n_cont:]

    if n_cont:
        cf_cont = x0c[:, None, :] + gc * v
        if hard:                                   # closed -> EXACTLY the factual value
            cf_cont = torch.where(gc > 0.5, x0c[:, None, :] + v, x0c[:, None, :])
    else:
        cf_cont = x0c[:, None, :].expand(B, H, 0)

    cat_dims = [K for _, K in cat_specs]
    offs = np.cumsum([0] + cat_dims)
    soft_parts, int_cols = [], []
    for j in range(n_catcols):
        orig = x0k[:, None, offs[j]:offs[j + 1]].expand(B, H, cat_dims[j])
        p = F.softmax(logits[j], dim=-1)
        gj = gk[:, :, j:j + 1]
        if hard:
            am = F.one_hot(p.argmax(-1), cat_dims[j]).float()
            soft_parts.append(torch.where(gj > 0.5, am, orig))
            int_cols.append(torch.where(gj[:, :, 0] > 0.5, p.argmax(-1),
                                        orig.argmax(-1)))
        else:
            mix = gj * p + (1 - gj) * orig
            soft_parts.append(mix)
            int_cols.append(mix.argmax(-1))        # decode for the black box only

    cf_soft = (torch.cat(soft_parts, dim=-1) if soft_parts
               else torch.zeros(B, H, 0, device=gates.device))
    cf_int = (torch.stack(int_cols, dim=-1).cpu().numpy() if int_cols
              else np.zeros((B, H, 0), dtype=int))
    return cf_cont, cf_soft, cf_int


# ── per-head movement cost (vectorised over the head axis) ───────────────────

def head_movement_cost(gc, v, gk, probs, orig_oh, cont_sd):
    """Per-head, per-row symmetric movement cost (B,H) -- the multi-head form of
    the single-head movement cost, same pricing for both feature types."""
    total = None
    if v is not None and gc.shape[-1] > 0:
        total = ((gc * v) / cont_sd).abs().sum(-1)
    for j in range(len(probs)):
        p_orig = (probs[j] * orig_oh[j]).sum(-1)          # (B,H)
        term = gk[:, :, j] * (1.0 - p_orig)
        total = term if total is None else total + term
    return total if total is not None else torch.zeros(gk.shape[0], gk.shape[1],
                                                       device=gk.device)


# ── Phase 2 training: one gate per head, flow frozen ─────────────────────────

def train_head_gate(model, aux, X0_raw, col_spec, cont_mu, cont_sd,
                    tau_conf=0.9999, k_target=1.0, beta=0.3, hinge_mode="soft",
                    n_epochs=2500, batch_size=512, lr=1e-3, temp0=2.0, temp1=0.2,
                    immutable_mask=None, w_move=0.375, budget_mode="linear",
                    gate_wd=0.0, head_mode="all", softmin_tau=1.0,
                    hidden_dim=128, n_layers=3):
    """Train head-specific gates with the multi-head transport FROZEN.

    head_mode picks how the per-head objectives are combined per instance:
      "all"     every head must stay valid and sparse (the closest generalisation of
                the published single-head gate; the spec's starting point)
      "best"    only the best candidate per factual is trained (hard min)
      "softmin" soft minimum over the complete per-head objective

    Returns a HeadGateNet carrying ._infer_temp and ._immutable, matching the
    single-head gate's contract.
    """
    import math
    from flowcf import encode_features, _to_tensor
    from multihead import _endpoint_at_zero, _surrogate_logit_heads

    X0c, X0k_oh, _ = encode_features(X0_raw, col_spec)
    x0c, x0k = _to_tensor(X0c, X0k_oh)
    H = model.num_heads
    cont_idx, cat_specs = _col_indices(col_spec)
    n_cont, n_catcols = len(cont_idx), len(cat_specs)
    n_cols = n_cont + n_catcols

    with torch.no_grad():                                   # flow frozen
        _, _, v, logits = _endpoint_at_zero(model, x0c, x0k)
        v = v.detach() if v is not None else None
        probs = [F.softmax(l, -1).detach() for l in logits]
    cat_dims = [K for _, K in cat_specs]
    offs = np.cumsum([0] + cat_dims)
    orig_oh = [x0k[:, None, offs[j]:offs[j + 1]].expand(len(x0c), H, cat_dims[j])
               for j in range(n_catcols)]

    tau_logit = math.log(tau_conf / (1.0 - tau_conf))
    keep = (torch.tensor(1.0 - np.asarray(immutable_mask, np.float32), device=DEVICE)
            if immutable_mask is not None else None)

    g = HeadGateNet(n_cont, x0k.shape[1], n_cols,
                    hidden_dim=hidden_dim, n_layers=n_layers).to(DEVICE)
    opt = torch.optim.Adam(g.parameters(), lr=lr, weight_decay=gate_wd)

    for e in range(n_epochs):
        frac = e / max(1, n_epochs - 1)
        temp = temp0 + (temp1 - temp0) * frac
        i = torch.randperm(len(x0c), device=DEVICE)[:batch_size]
        vi = v[i] if v is not None else None
        pi = [p[i] for p in probs]
        oi = [o[i] for o in orig_oh]

        gate = torch.sigmoid(g(x0c[i], x0k[i], vi, pi) / temp)     # (B,H,n_cols)
        if keep is not None:
            gate = gate * keep
        gc, gk = gate[:, :, :n_cont], gate[:, :, n_cont:]

        # expand(-1,H,-1), not [:,None,:]: with n_cont==0 the latter leaves a size-1
        # head axis, so _surrogate_logit_heads reads H=1 and feeds the surrogate
        # (B, H*D) instead of (B*H, D). Only bites on all-categorical data.
        cf_cont = ((x0c[i][:, None, :] + gc * vi) if n_cont
                   else x0c[i][:, None, :].expand(-1, H, -1))
        parts = [gk[:, :, j:j + 1] * pi[j] + (1 - gk[:, :, j:j + 1]) * oi[j]
                 for j in range(n_catcols)]
        cf_soft = (torch.cat(parts, -1) if parts
                   else torch.zeros(len(i), H, 0, device=DEVICE))

        lg = _surrogate_logit_heads(aux, cf_cont, cf_soft, cont_mu, cont_sd)   # (B,H)
        Lval = (F.softplus(tau_logit - lg) if hinge_mode == "soft"
                else F.relu(tau_logit - lg))                                    # (B,H)
        # Same formula as budget_penalty(), but kept PER HEAD: that function reduces to
        # a scalar with .mean(), which would make the budget term identical across heads
        # and silently drop it out of the min in head_mode "best"/"softmin".
        excess = F.relu(gate.sum(-1) - k_target)                                # (B,H)
        Lbud = excess.pow(2) if budget_mode == "quadratic" else excess
        Lmov = (head_movement_cost(gc, vi, gk, pi, oi, cont_sd) if w_move > 0
                else torch.zeros_like(Lval))
        obj = Lval + beta * Lbud + w_move * Lmov                                # (B,H)

        if head_mode == "all":
            loss = obj.mean()
        elif head_mode == "best":
            loss = obj.min(dim=1).values.mean()
        elif head_mode == "softmin":
            loss = (-softmin_tau * torch.logsumexp(-obj / softmin_tau, dim=1)).mean()
        else:
            raise ValueError(f"head_mode must be all|best|softmin, got {head_mode!r}")

        opt.zero_grad(); loss.backward(); opt.step()

    g.eval()
    for p in g.parameters():
        p.requires_grad_(False)
    g._infer_temp = temp1
    g._immutable = immutable_mask
    g._head_mode = head_mode
    return g


@torch.no_grad()
def sample_head_gated(model, gate, X0_raw, col_spec, gate_thr=0.5, temp=None,
                      immutable_mask=None):
    """Hard-gated candidates for every head: the Phase-2 inference path.

    Returns (cf_cont (N,H,dc) np, cf_int (N,H,ncat) np, cf_soft (N,H,sumK) np,
             mask (N,H,n_cols) np).
    """
    from flowcf import encode_features, _to_tensor
    from multihead import _endpoint_at_zero

    model.eval()
    X0c, X0k_oh, _ = encode_features(X0_raw, col_spec)
    x0c, x0k = _to_tensor(X0c, X0k_oh)
    _, _, v, logits = _endpoint_at_zero(model, x0c, x0k)
    probs = [F.softmax(l, -1) for l in logits]
    if gate is None:
        # Step-1-only ablation (Appendix C.4): every feature open, through the same
        # code path as a real gate, so the ablation arms differ by the gate alone.
        mask = torch.ones(x0c.shape[0], model.num_heads, len(col_spec), device=DEVICE)
    else:
        temp = temp if temp is not None else getattr(gate, "_infer_temp", 0.2)
        mask = (torch.sigmoid(gate(x0c, x0k, v, probs) / temp) > gate_thr).float()
    imm = immutable_mask if immutable_mask is not None else getattr(gate, "_immutable", None)
    if imm is not None:
        mask = mask * torch.tensor(1.0 - np.asarray(imm, np.float32), device=DEVICE)

    cf_cont, cf_soft, cf_int = apply_head_gate(x0c, x0k, v, logits, mask, col_spec,
                                               hard=True)
    return (cf_cont.cpu().numpy(), cf_int, cf_soft.cpu().numpy(), mask.cpu().numpy())


# ── Phase 3: joint co-tuning of the multi-head flow through frozen per-head gates ──

def train_joint_multihead(model, gate, aux, X0_raw, col_spec, cont_mu, cont_sd,
                          lam_anchor=0.0, tau_conf=0.9999, beta=0.3, k_target=1.0,
                          w_prox=0.0, w_move=0.375, w_catflip=0.0, catflip_margin=0.0,
                          hinge_mode="soft",
                          lr_flow=5e-4, epochs=1500, batch_size=512,
                          temp0=2.0, temp1=0.2, flow_ramp=0.3, prox_norm="l1",
                          immutable_mask=None, budget_mode="linear",
                          head_mode="all", gate_detach=True, norm_drift=False):
    """Multi-head Step 3: unfreeze the flow, keep the per-head gates fixed.

    The multi-head analogue of train_joint_mixed. Every loss term is computed PER HEAD
    and combined by `head_mode`, and `lam_anchor` is a per-head drift: head h is pulled
    toward ITS OWN Stage-1 transport, not toward a shared one.

    gate_detach
        The published gate reads x only, so freezing it really freezes the mask. This
        gate reads (x, delta_h), so the mask moves as the flow moves. With
        gate_detach=True (default) the displacement is detached on the way into the
        gate: the mask still tracks the flow, but the flow gets no gradient credit for
        reshaping its own gate -- which is the closest analogue to the published
        "frozen gate". False lets the flow optimise through the gate, which it can
        exploit by opening columns.

    Returns (co-tuned model, gate, stats).
    """
    import copy
    import math
    from flowcf import encode_features, _to_tensor
    from multihead import _endpoint_at_zero, _surrogate_logit_heads

    model = copy.deepcopy(model)
    for p in model.parameters():
        p.requires_grad_(True)
    frozen = copy.deepcopy(model).eval()
    for p in frozen.parameters():
        p.requires_grad_(False)
    for p in gate.parameters():
        p.requires_grad_(False)

    X0c, X0k_oh, _ = encode_features(X0_raw, col_spec)
    x0c, x0k = _to_tensor(X0c, X0k_oh)
    N, H = len(x0c), model.num_heads
    cont_idx, cat_specs = _col_indices(col_spec)
    n_cont, n_catcols = len(cont_idx), len(cat_specs)
    cat_dims = [K for _, K in cat_specs]
    offs = np.cumsum([0] + cat_dims)
    orig_oh = [x0k[:, None, offs[j]:offs[j + 1]].expand(N, H, cat_dims[j])
               for j in range(n_catcols)]

    with torch.no_grad():                       # Stage-1 reference for the drift term
        _, _, vb, logits_b = _endpoint_at_zero(frozen, x0c, x0k)
        vb = vb.detach() if vb is not None else None
        logits_b = [l.detach() for l in logits_b]

    tau_logit = math.log(tau_conf / (1.0 - tau_conf))
    keep = (torch.tensor(1.0 - np.asarray(immutable_mask, np.float32), device=DEVICE)
            if immutable_mask is not None else None)
    opt = torch.optim.Adam(model.parameters(), lr=lr_flow)

    for e in range(epochs):
        frac = e / max(1, epochs - 1)
        temp = temp0 + (temp1 - temp0) * frac
        for pg in opt.param_groups:                       # two-timescale ramp
            pg["lr"] = lr_flow * min(1.0, frac / flow_ramp)

        i = torch.randperm(N, device=DEVICE)[:batch_size]
        _, _, v, logits = _endpoint_at_zero(model, x0c[i], x0k[i])
        probs = [F.softmax(l, -1) for l in logits]

        gv = (v.detach() if (gate_detach and v is not None) else v)
        gp = [p.detach() for p in probs] if gate_detach else probs
        g = torch.sigmoid(gate(x0c[i], x0k[i], gv, gp) / temp)
        if keep is not None:
            g = g * keep
        gc, gk = g[:, :, :n_cont], g[:, :, n_cont:]

        cf_cont = ((x0c[i][:, None, :] + gc * v) if n_cont
                   else x0c[i][:, None, :].expand(-1, H, -1))
        oi = [o[i] for o in orig_oh]
        parts = [gk[:, :, j:j + 1] * probs[j] + (1 - gk[:, :, j:j + 1]) * oi[j]
                 for j in range(n_catcols)]
        cf_soft = (torch.cat(parts, -1) if parts
                   else torch.zeros(len(i), H, 0, device=DEVICE))

        lg = _surrogate_logit_heads(aux, cf_cont, cf_soft, cont_mu, cont_sd)   # (B,H)
        Lval = (F.softplus(tau_logit - lg) if hinge_mode == "soft"
                else F.relu(tau_logit - lg))
        excess = F.relu(g.sum(-1) - k_target)
        Lbud = excess.pow(2) if budget_mode == "quadratic" else excess
        if n_cont and w_prox > 0:
            Lprox = ((gc * v).abs().sum(-1) if prox_norm == "l1"
                     else (gc * v).pow(2).sum(-1))
        else:
            Lprox = torch.zeros_like(Lval)
        Lmov = (head_movement_cost(gc, v, gk, probs, oi, cont_sd) if w_move > 0
                else torch.zeros_like(Lval))

        # COUNT-shaped categorical sparsity. w_move already charges the probability
        # MASS moved off the factual category (a magnitude), but the metric counts
        # COLUMN FLIPS. This hinge is ~0 whenever the factual category still wins --
        # however narrowly -- and positive only when a competitor leads, so it pays
        # only for changes that actually show up in Sparsity Cat. The gate is frozen,
        # so this works purely through the flow's own arg-max.
        Lflip = torch.zeros_like(Lval)
        if w_catflip > 0 and n_catcols:
            for j in range(n_catcols):
                pj, oj = probs[j], oi[j]
                p_orig = (pj * oj).sum(-1)                       # (B,H)
                p_other = (pj - oj * 1e9).max(-1).values         # best NON-factual
                Lflip = Lflip + gk[:, :, j] * F.relu(
                    p_other - p_orig + catflip_margin)
            Lflip = Lflip / n_catcols

        Lanc = torch.zeros_like(Lval)                      # PER-HEAD drift
        if lam_anchor > 0:
            # The published drift term adds RAW-UNIT squared velocity change to
            # LOGIT-unit squared change, unnormalised. Measured magnitudes span six
            # orders of magnitude across datasets (3e2 on magic, 5.6e8 on Credit
            # default) and the categorical block dominates the mixed ones 3-16x, so a
            # single global lam_anchor is not a single constraint. norm_drift puts both
            # blocks in comparable per-dimension units.
            if v is not None:
                dv = (v - vb[i])
                if norm_drift:
                    dv = dv / cont_sd
                Lanc = Lanc + ((dv ** 2).mean(-1) if norm_drift else (dv ** 2).sum(-1))
            for j in range(n_catcols):
                dl = (logits[j] - logits_b[j][i]) ** 2
                Lanc = Lanc + (dl.mean(-1) / max(n_catcols, 1) if norm_drift
                               else dl.sum(-1))

        obj = (Lval + beta * Lbud + w_prox * Lprox + w_move * Lmov
               + w_catflip * Lflip + lam_anchor * Lanc)
        if head_mode == "all":
            loss = obj.mean()
        elif head_mode == "best":
            loss = obj.min(dim=1).values.mean()
        else:
            raise ValueError(f"head_mode must be all|best, got {head_mode!r}")

        opt.zero_grad(); loss.backward(); opt.step()

    model.eval()
    return model, gate, {"lam_anchor": lam_anchor, "gate_detach": gate_detach,
                         "epochs": epochs, "head_mode": head_mode,
                         "w_catflip": w_catflip, "norm_drift": norm_drift}
