"""Empirical sup_i alpha_i (the theorem's rho) on the same test videos used by
ltc_bound_verify.py, on both the clean and the blackout trajectory.

The contraction guarantee of Section III uses rho = sup_i alpha_i, while the
main text reports the 95th-percentile surrogate rho_95. This probe measures the
supremum over all (timestep, unit) pairs so the sup-based ceiling
Delta_s = L_f * Delta_e / (1 - sup alpha) can be computed exactly.
"""

import argparse
import json
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as cfgmod
from data import TestDataset, test_collate
from robust_eval_ldvn import build_model
from ltc_bound_verify import cell_step_stats, model_step, softplus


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
    dt = cell._ode_unfolds / float(model.dyn.elapsed[0])
    ct = softplus(cell._params["cm"]).new_full((cell.state_size,), dt)

    a_clean, a_black = [], []
    n = 0
    with torch.no_grad():
        for xs, ts, _ in loader:
            if n >= ap.max_videos:
                break
            n += 1
            x = xs[0].to(device)
            t = ts[0].to(device)
            T = x.shape[0]
            v = torch.zeros(1, cell.state_size, device=device)
            for i in range(T):
                z, _ = model_step(model, x[i:i + 1], t[i:i + 1])
                v, a, _ = cell_step_stats(cell, z, v, ct)
                a_clean.append(float(a.max().item()))
            s = T // 4
            t_b = t.clone()
            t_b[s:min(T, s + 24)] = 0.5
            v = torch.zeros(1, cell.state_size, device=device)
            for i in range(T):
                z, _ = model_step(model, x[i:i + 1], t_b[i:i + 1])
                v, a, _ = cell_step_stats(cell, z, v, ct)
                a_black.append(float(a.max().item()))

    ac = np.array(a_clean)
    ab = np.array(a_black)
    out = {
        "checkpoint": os.path.basename(ap.checkpoint),
        "dataset": ap.dataset,
        "n_videos": n,
        "sup_alpha_clean": float(ac.max()),
        "sup_alpha_black": float(ab.max()),
        "p99_alpha_clean": float(np.percentile(ac, 99)),
        "p99_alpha_black": float(np.percentile(ab, 99)),
        "mean_alpha_clean": float(ac.mean()),
        "mean_alpha_black": float(ab.mean()),
    }
    out_dir = os.path.join(cfgmod.parser.get_default("out_dir"), "robust")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "sup_alpha_{}_{}.json".format(ap.dataset, ap.tag))
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))
    print("[Saved]", path)


if __name__ == "__main__":
    main()
