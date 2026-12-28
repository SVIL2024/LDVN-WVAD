"""Dynamics-drift diagnostic for the official-ncps teacher-anchored LDVN.

Measures the label-free dynamics proxy from the official LTCCell state:
  - input-dependence / temporal variation of the proxy,
  - drift rho = |mean_t(p) - mean_{t-1}(p)| for clean vs corrupted teacher
    evidence on anomalous segments, and a KS two-sample test.
This links the LNN's internal dynamics to evidence reliability.
"""

import os
import sys
import json
import argparse

import numpy as np
import torch
from scipy.stats import ks_2samp
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as cfgmod
from data import TestDataset, test_collate
from ldvn_model import LDVN
from unified_model import UnifiedScorer


def collect(model, loader, device, max_videos=290):
    model.eval()
    rhos, gates, gts = [], [], []
    gt_all = loader.dataset.meta["gt"]
    lens = loader.dataset.meta["lens"]
    with torch.no_grad():
        for i, (xs, ts, _) in enumerate(loader):
            if i >= max_videos:
                break
            x = xs[0].unsqueeze(0).to(device)
            t = ts[0].unsqueeze(0).to(device)
            _, diag = model(x, teacher=t)
            if "gate" in diag:
                p = diag["gate"][0].cpu().numpy()      # (T,H) read-only proxy
            else:
                # UnifiedScorer: derive read-only dynamics proxy from the
                # official LTC state displacement (same log||dh|| principle).
                h = diag["h"][0].cpu().numpy()         # (T,H)
                dh = np.abs(np.diff(h, axis=0))
                dh = np.concatenate([dh[:1], dh], axis=0)
                p = np.log(dh + 1e-5)
            gbar = p.mean(axis=1)                       # (T,)
            rho = np.abs(np.diff(gbar))
            rho = np.concatenate([[0.0], rho])
            rhos.append(rho)
            gates.append(p)
            L = x.shape[1]
            start = sum(lens[:i]) * 16
            seg = gt_all[start:start + L * 16].reshape(-1, 16).max(axis=1)
            gts.append(seg)
    return np.concatenate(rhos), np.concatenate(gates), np.concatenate(gts)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--tag", default="ta_ltc_ncp")
    p.add_argument("--dataset", default="ucf")
    p.add_argument("--noise", type=float, default=0.3)
    p.add_argument("--device", default=None)
    a = p.parse_args()

    state = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    cfg = state["cfg"]
    cfg["dataset"] = a.dataset
    device = torch.device(a.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    sd = state["model_state_dict"]
    if any(k.startswith("dyn.") for k in sd):
        model = LDVN(cfg)
    else:
        model = UnifiedScorer(cfg)
    model.to(device)
    model.load_state_dict(sd)

    ds_clean = TestDataset(cfg, seed=int(cfg["seed"]) + 1000, teacher_noise=0.0)
    clean = collect(model, DataLoader(ds_clean, batch_size=1, shuffle=False,
                                      collate_fn=test_collate), device)
    ds_noise = TestDataset(cfg, seed=int(cfg["seed"]) + 1000, teacher_noise=a.noise)
    noisy = collect(model, DataLoader(ds_noise, batch_size=1, shuffle=False,
                                      collate_fn=test_collate), device)

    rho_c, gate_c, gt_c = clean
    rho_n, gate_n, gt_n = noisy
    mask = gt_c > 0.5
    res = {
        "gate_std_over_time": float(gate_c.std(axis=0).mean()),
        "gate_std_over_units": float(gate_c.std(axis=1).mean()),
        "rho_clean_anom_mean": float(rho_c[mask].mean()),
        "rho_noisy_anom_mean": float(rho_n[mask].mean()),
        "ks_rho_clean_vs_noisy": float(ks_2samp(rho_c[mask], rho_n[mask]).statistic),
        "ks_p_rho": float(ks_2samp(rho_c[mask], rho_n[mask]).pvalue),
    }
    out = {"checkpoint": os.path.basename(a.checkpoint), "noise": a.noise, "result": res}
    out_dir = os.path.join(cfgmod.parser.get_default("out_dir"), "robust")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"dynamics_diag_{a.dataset}_{a.tag}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(res, indent=1))
    print("saved", path)


if __name__ == "__main__":
    main()
