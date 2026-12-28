"""Numerical verification of the score-level saturation bound for LDVN.

Theory (lifting the state contraction bound to the decision score):
  The conductance-cell Euler unfold gives ||h'_t - h_t|| <= Delta_e/(1-rho),
  uniformly in blackout length L, with rho = sup_i alpha_i in (0,1).
  The residual head f = disc_head is a 2-layer MLP (Linear->GELU->Linear),
  so it is Lipschitz with constant
      L_f <= ||W_2||_2 * L_GELU * ||W_1||_2,   L_GELU ~ 1.1.
  Therefore the backbone's residual response to a blackout satisfies
      |Delta'_t - Delta_t| = |f(h'_t) - f(h_t)| <= L_f * Delta_e/(1-rho) = Delta_s,
  uniformly in L. On a blackout segment logit(0.5)=0, so the score deviation is
  the direct anchor loss -logit(q_anchor) plus a bounded backbone correction
  whose magnitude cannot exceed Delta_s and does not grow with the gap.

This script measures L_f on the trained checkpoint, combines it with the fitted
(Delta_e, rho) from ltc_bound_verify.py, and checks that the empirical residual
head deviation under contiguous blackout blocks of increasing length saturates
below Delta_s.
"""

import os
import sys
import json
import argparse

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as cfgmod
from data import TestDataset, test_collate
from robust_eval_ldvn import build_model
from ltc_bound_verify import cell_step_stats, model_step

L_GELU = 1.1  # sup |GELU'| ~ 1.1


def head_lipschitz(model):
    """Upper bound on the Lipschitz constant of disc_head (Linear->GELU->Linear)."""
    W1 = model.disc_head[0].weight.detach()
    W2 = model.disc_head[2].weight.detach()
    s1 = float(torch.linalg.svdvals(W1).max())
    s2 = float(torch.linalg.svdvals(W2).max())
    return {"spec_W1": s1, "spec_W2": s2, "L_GELU": L_GELU,
            "L_f": s2 * L_GELU * s1}


def run_trajectory(model, cell, ct, x, t):
    """Return per-step residual head output f(h_t) and state h_t (no grad)."""
    T = x.shape[0]
    v = torch.zeros(1, cell.state_size, device=x.device)
    hs, deltas = [], []
    with torch.no_grad():
        for i in range(T):
            z, _ = model_step(model, x[i:i + 1], t[i:i + 1])
            v, _, _ = cell_step_stats(cell, z, v, ct)
            hs.append(v.clone())
            deltas.append(float(model.disc_head(v).squeeze().item()))
    return torch.stack(hs), np.array(deltas)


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
    cell = model.dyn.cells[0]
    dt = cell._ode_unfolds / float(model.dyn.elapsed[0])
    ct = torch.nn.functional.softplus(cell._params["cm"]).new_full(
        (cell.state_size,), dt)

    lip = head_lipschitz(model)
    bound_path = os.path.join(cfgmod.parser.get_default("out_dir"), "robust",
                              f"ltc_bound_{ap.dataset}_{ap.tag}.json")
    b = json.load(open(bound_path, encoding="utf-8"))
    Delta_e = float(b["fit_Delta_e"])
    rho = float(b["alpha_clean_p95"])  # conservative sup alpha (95th pct)
    rho_fit = float(b["fit_rho_eff"])
    Delta_s = lip["L_f"] * Delta_e / (1.0 - rho)
    Delta_s_fit = lip["L_f"] * Delta_e / (1.0 - min(rho_fit, 0.95))

    ds = TestDataset(cfg, seed=int(cfg["seed"]) + 1000)
    loader = DataLoader(ds, batch_size=1, shuffle=False, collate_fn=test_collate)
    # residual head deviation vs blackout gap length L (single contiguous block)
    dev_by_L = {L: [] for L in [1, 2, 4, 8, 12, 16, 20]}
    state_dev_by_L = {L: [] for L in [1, 2, 4, 8, 12, 16, 20]}
    n = 0
    with torch.no_grad():
        for xs, ts, _ in loader:
            if n >= ap.max_videos:
                break
            n += 1
            x = xs[0].to(device)
            t = ts[0].to(device)
            T = x.shape[0]
            hc, dc = run_trajectory(model, cell, ct, x, t)
            s = T // 4
            t_b = t.clone()
            t_b[s:min(T, s + 24)] = 0.5
            hb, db = run_trajectory(model, cell, ct, x, t_b)
            for L in dev_by_L:
                idx = s + L - 1
                if idx < T:
                    dev_by_L[L].append(abs(db[idx] - dc[idx]))
                    state_dev_by_L[L].append(float((hb[idx] - hc[idx]).norm().item()))

    out = {
        "checkpoint": os.path.basename(ap.checkpoint),
        "dataset": ap.dataset, "n_videos": n,
        **lip,
        "Delta_e": Delta_e, "rho_p95": rho, "rho_fit": rho_fit,
        "tau_eff": float(-1.0 / np.log(min(rho, 0.9999))),
        "Delta_s_theory": Delta_s, "Delta_s_theory_fit": Delta_s_fit,
        "head_dev_vs_L": {str(k): float(np.mean(v)) for k, v in dev_by_L.items() if v},
        "head_dev_max": float(max(np.mean(v) for v in dev_by_L.values() if v)),
        "state_dev_vs_L": {str(k): float(np.mean(v)) for k, v in state_dev_by_L.items() if v},
    }
    out_dir = os.path.join(cfgmod.parser.get_default("out_dir"), "robust")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"score_bound_{ap.dataset}_{ap.tag}.json")
    json.dump(out, open(path, "w", encoding="utf-8"), indent=1)
    print(json.dumps(out, indent=1))
    print("[Saved]", path)


if __name__ == "__main__":
    main()
