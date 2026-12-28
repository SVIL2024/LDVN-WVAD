"""Numerical verification of the blackout state-error bound for the official
ncps LTCCell used by LDVN.

Derived directly from LTCCell._ode_solver (implicit_param_constraints=True):
each Euler unfold is a convex combination

    v <- alpha * v + (1 - alpha) * e_bar

with   cm_t = softplus(cm) / (elapsed_time / U),
       G_i(v,x) = softplus(gleak)_i + sum_j a_ij(v) + sum_s b_is(x),
       alpha_i = cm_t_i / (cm_t_i + G_i(v,x))  in (0,1),
       e_bar_i = [gleak_i*vleak_i + sum_j a_ij*erev_ij + sum_s b_is*sensory_erev_is] / G_i,
where a_ij = softplus(w)_ij * mask_ij * sigmoid(sigma_ij*(v_j-mu_ij)) and
b_is = softplus(sensory_w)_is * mask_is * sigmoid(sensory_sigma_is*(x_s - sensory_mu_is)).
Because |erev|, |sensory_erev|, |vleak| <= E_max, we have |e_bar_i| <= E_max and
consequently |h_{t,i}| <= E_max for all t and all inputs (bounded state).

Two states h_t (clean) and h_t' (blackout) driven from the same pre-blackout
state satisfy the one-step contraction-plus-forcing bound
    ||h'_{t+1} - h_{t+1}|| <= rho * ||h'_t - h_t|| + (1 - rho) * Delta_e,
with rho = sup alpha_i > 0 and Delta_e = sup ||e_bar(x') - e_bar(x)||, hence over
a blackout of length L:
    ||h'_{s+L} - h_{s+L}|| <= Delta_e * (1 - rho^L) <= Delta_e,
i.e. the deviation saturates and is bounded independently of L. A memoryless
linear scorer has rho = 0 and jumps immediately to its full forcing.

This script measures alpha (retention factor / effective time constant), E_max,
and saturation of state deviation vs blackout length on the trained checkpoint.
"""

import os
import sys
import json
import argparse

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as cfgmod
from data import TestDataset, test_collate
from robust_eval_ldvn import build_model
from structural_robust_eval import corrupt_teacher


def softplus(x):
    return F.softplus(x)


def cell_step_stats(cell, x_in, v, ct):
    """Compute (v_new, alpha_i, e_bar_i) for one official LTCCell step, no grad."""
    p = cell._params
    dt = ct  # cm_t = cm / (elapsed_time / U)
    cm_t = softplus(p["cm"]) * dt
    gleak = softplus(p["gleak"])
    w_p = softplus(p["w"]) * p["sparsity_mask"]
    sw_p = softplus(p["sensory_w"]) * p["sensory_sparsity_mask"]
    with torch.no_grad():
        # shapes: x_in (1,S), v (1,H); activations broadcast to (1,S,H)/(1,H,H)
        sb = sw_p * torch.sigmoid(
            p["sensory_sigma"] * (x_in.unsqueeze(-1) - p["sensory_mu"]))
        w_den_s = sb.sum(1)                        # (1,H)
        w_num_s = (sb * p["sensory_erev"]).sum(1)  # (1,H)
        v_pre = v
        U = cell._ode_unfolds
        alphas, ebars = [], []
        for _ in range(U):
            wb = w_p * torch.sigmoid(
                p["sigma"] * (v_pre.unsqueeze(-1) - p["mu"]))
            w_den = wb.sum(1) + w_den_s            # (1,H)
            w_num = (wb * p["erev"]).sum(1) + w_num_s
            G = gleak + w_den
            alpha = cm_t / (cm_t + G)
            e_bar = (gleak * p["vleak"] + w_num) / G
            v_pre = alpha * v_pre + (1 - alpha) * e_bar
            alphas.append(alpha)
            ebars.append(e_bar)
        return v_pre[0], torch.stack(alphas).mean(0)[0], torch.stack(ebars).mean(0)[0]


def model_step(model, x, t, state=None):
    """One step of LDVN's projection + official LTCCell (no grad)."""
    with torch.no_grad():
        # replicate LDVN evidence gating exactly
        if x.dim() == 2:
            x = x.unsqueeze(0)  # (1,512) -> (1,1,512)
        if t.dim() == 2:
            t = t.unsqueeze(0)  # (1,K) -> (1,1,K)
        teacher = t
        if getattr(model, "adaptive_gate", False) and model.aux_gate_logits is not None:
            g = torch.sigmoid(model.aux_gate_logits).view(1, 1, -1)
            anchor = teacher[..., 0:1]
            t_in = torch.cat([anchor, teacher[..., 1:] * g], dim=-1)
        else:
            t_in = teacher
        z = model.proj(torch.cat([x, t_in], dim=-1))
        z = model.dyn.drop(z[:, 0])
        cell = model.dyn.cells[0]
        ct = softplus(cell._params["cm"]).new_full(
            (cell.state_size,), float(model.dyn.elapsed[0]) / cell._ode_unfolds)
        return z, ct


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--dataset", default="ucf")
    p.add_argument("--tag", default="l1_gate")
    p.add_argument("--max-videos", type=int, default=60)
    p.add_argument("--device", default=None)
    ap = p.parse_args()

    state = torch.load(ap.checkpoint, map_location="cpu", weights_only=False)
    device = torch.device(ap.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model, cfg = build_model(state, device)
    cfg["dataset"] = ap.dataset
    model.eval()
    ds = TestDataset(cfg, seed=int(cfg["seed"]) + 1000)
    loader = DataLoader(ds, batch_size=1, shuffle=False, collate_fn=test_collate)

    cell = model.dyn.cells[0]
    E_max = float(max(cell._params["erev"].abs().max(),
                      cell._params["sensory_erev"].abs().max(),
                      cell._params["vleak"].abs().max()))
    # official: cm_t = softplus(cm) / (elapsed_time / U) = softplus(cm) * U / elapsed
    dt = cell._ode_unfolds / float(model.dyn.elapsed[0])
    ct = softplus(cell._params["cm"]).new_full((cell.state_size,), dt)

    alpha_clean, alpha_black, hmax_clean, hmax_black = [], [], [], []
    # Depths strictly inside the contiguous block [s, s+24) so every point
    # reflects deviation during the blackout (not post-block recovery).
    dev_by_depth = {L: [] for L in [1, 2, 4, 8, 12, 16, 20]}
    n = 0
    with torch.no_grad():
        for xs, ts, _ in loader:
            if n >= ap.max_videos:
                break
            n += 1
            x = xs[0].to(device)       # (T,512)
            t = ts[0].to(device)       # (T,K)
            T = x.shape[0]
            # clean trajectory
            v = torch.zeros(1, cell.state_size, device=device)
            vc = []
            for i in range(T):
                z, _ = model_step(model, x[i:i+1], t[i:i+1])
                v, a, _ = cell_step_stats(cell, z, v, ct)
                vc.append(v.clone())
                alpha_clean.append(a.cpu().numpy())
                hmax_clean.append(float(v.abs().max()))
            # blackout trajectory: one contiguous block starting at T//4
            s = T // 4
            t_b = corrupt_teacher(t.unsqueeze(0), "blackout", 0.4,
                                  np.random.default_rng(1234 + n)).squeeze(0)
            # force a single contiguous block [s, s+24) to 0.5
            t_b = t.clone()
            t_b[s:min(T, s + 24)] = 0.5
            v = torch.zeros(1, cell.state_size, device=device)
            for i in range(T):
                z, _ = model_step(model, x[i:i+1], t_b[i:i+1])
                v, a, _ = cell_step_stats(cell, z, v, ct)
                alpha_black.append(a.cpu().numpy())
                hmax_black.append(float(v.abs().max()))
                d = i - s
                if d in dev_by_depth and d >= 0:
                    dev_by_depth[d].append(float((v - vc[i]).norm().item()))

    ac = np.concatenate(alpha_clean)
    ab = np.concatenate(alpha_black)
    rho_clean = float(np.percentile(ac, 95))
    rho_black = float(np.percentile(ab, 95))
    # effective time constant in segments: tau = -1 / ln(rho) for block-level
    # per-step alpha is the retention per unfold; report mean and 95th pct
    depths = sorted(dev_by_depth)
    dev = {str(k): float(np.mean(dev_by_depth[k])) for k in depths if dev_by_depth[k]}
    # fit saturation: dev(L) ~ Delta_e * (1 - rho_eff^L)
    Ls = np.array([k for k in depths if dev_by_depth[k]], dtype=float)
    Ds = np.array([dev[str(int(k))] for k in Ls])
    best = None
    for r in np.linspace(0.50, 0.999, 200):
        base = (1 - r ** Ls)
        De = float((Ds * base).sum() / (base ** 2).sum().clip(min=1e-9))
        err = float(((De * base - Ds) ** 2).mean())
        if best is None or err < best[0]:
            best = (err, r, De)
    out = {
        "checkpoint": os.path.basename(ap.checkpoint),
        "dataset": ap.dataset, "n_videos": n,
        "E_max": E_max,
        "max_abs_state_clean": max(hmax_clean),
        "max_abs_state_blackout": max(hmax_black),
        "alpha_clean_mean": float(ac.mean()), "alpha_clean_p95": rho_clean,
        "alpha_black_mean": float(ab.mean()), "alpha_black_p95": rho_black,
        "tau_eff_steps_p95_clean": float(-1.0 / np.log(min(rho_clean, 0.9999))),
        "tau_eff_steps_p95_black": float(-1.0 / np.log(min(rho_black, 0.9999))),
        "dev_vs_depth": dev,
        "fit_rho_eff": best[1], "fit_Delta_e": best[2], "fit_mse": best[0],
    }
    out_dir = os.path.join(cfgmod.parser.get_default("out_dir"), "robust")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"ltc_bound_{ap.dataset}_{ap.tag}.json")
    json.dump(out, open(path, "w"), indent=1)
    print(json.dumps(out, indent=1))
    print("[Saved]", path)


if __name__ == "__main__":
    main()
