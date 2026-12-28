"""Diagnostic: is the time constant genuinely input-dependent (H1)?

Loads a trained liquid checkpoint, runs it over held-out test features and
reports:
  - tau distribution spread (input-dependent vs const-tau control)
  - Spearman corr between tau and teacher evidence
  - log-tau drift (rho) for clean vs teacher-noise corruption
  - KS test for tau separability under corruption
"""

import os
import sys
import json

import numpy as np
from scipy.stats import spearmanr, ks_2samp
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as cfgmod
from data import TestDataset, test_collate
from models import MILModel

import torch


def collect(model, loader, device, max_videos=120):
    model.eval()
    taus, rhos, teachers, gts = [], [], [], []
    with torch.no_grad():
        for i, (xs, ts, _) in enumerate(loader):
            if i >= max_videos:
                break
            # batch_size=1 with test_collate -> xs/ts are length-1 lists
            x = xs[0].unsqueeze(0).to(device)
            t = ts[0].unsqueeze(0).to(device)
            _, diag = model(x, teacher=t, return_diag=True)
            tau = diag["tau"][0].cpu().numpy()          # (T,S)
            if "rho" in diag:
                rho = diag["rho"][0].cpu().numpy()
            else:
                rho = np.abs(np.diff(np.log(tau + 1e-9), axis=0)).mean(axis=1)
                rho = np.concatenate([[0.0], rho])
            taus.append(tau)
            rhos.append(rho)
            teachers.append(t[0].cpu().numpy())
            # reconstruct segment gt from full gt via clip length
            L = x.shape[1]
            gt = loader.dataset.meta["gt"]
            start = sum(loader.dataset.meta["lens"][:i]) * 16
            seg = gt[start:start + L * 16].reshape(-1, 16).max(axis=1)
            gts.append(seg)
    return (np.concatenate(taus), np.concatenate(rhos),
            np.concatenate(teachers), np.concatenate(gts))


def main():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--tag", default="tau")
    p.add_argument("--dataset", default="ucf")
    p.add_argument("--device", default=None)
    a = p.parse_args()

    base = cfgmod.parser.parse_args(["--dataset", a.dataset, "--arch", "liquid"])
    cfg = cfgmod.resolve(base)
    if a.device:
        cfg["device"] = a.device
    device = torch.device(cfg["device"])

    state = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    sc = state["cfg"]
    for k in ["arch", "d_model", "hidden", "n_scales", "topk_ratio", "teacher_input",
              "residual_calib", "use_tau_stability", "const_tau", "dataset", "tau_min", "tau_max"]:
        cfg[k] = sc.get(k, cfg.get(k))

    model = MILModel(cfg).to(device)
    model.load_state_dict(state["model_state_dict"])

    # clean collection
    ds_clean = TestDataset(cfg, seed=int(cfg["seed"]) + 1000, teacher_noise=0.0)
    clean = collect(model, DataLoader(ds_clean, batch_size=1, shuffle=False,
                                      collate_fn=test_collate), device)
    # corrupted collection
    ds_noise = TestDataset(cfg, seed=int(cfg["seed"]) + 1000, teacher_noise=0.3)
    noisy = collect(model, DataLoader(ds_noise, batch_size=1, shuffle=False,
                                      collate_fn=test_collate), device)

    tau_c, rho_c, teach_c, gt_c = clean
    tau_n, rho_n, teach_n, gt_n = noisy
    # focus on anomalous segments
    mask_c = gt_c > 0.5
    res = {}
    res["tau_mean"] = float(tau_c.mean())
    res["tau_std"] = float(tau_c.std())
    res["tau_min"] = float(tau_c.min())
    res["tau_max"] = float(tau_c.max())
    res["logtau_std"] = float(np.log(tau_c).std())
    res["corr_tau_teacher"] = float(spearmanr(tau_c.mean(axis=1), teach_c).statistic)
    res["rho_clean_anom_mean"] = float(rho_c[mask_c].mean()) if mask_c.sum() else 0.0
    res["rho_noisy_anom_mean"] = float(rho_n[mask_c].mean()) if mask_c.sum() else 0.0
    res["ks_rho_clean_vs_noisy"] = float(ks_2samp(rho_c[mask_c], rho_n[mask_c]).statistic) if mask_c.sum() else 0.0
    res["ks_p_rho"] = float(ks_2samp(rho_c[mask_c], rho_n[mask_c]).pvalue) if mask_c.sum() else 1.0
    res["beta"] = float(model.scorer.beta.item()) if hasattr(model.scorer, "beta") else None

    out = {"checkpoint": a.checkpoint, "result": res}
    os.makedirs(cfg["out_dir"], exist_ok=True)
    path = os.path.join(cfg["out_dir"], f"tau_analysis_{a.tag}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(res, indent=1))
    print("saved", path)


if __name__ == "__main__":
    main()
