"""Sweep test-time teacher-noise / feature-corruption levels for saved checkpoints.

Loads one checkpoint, evaluates AUC/AP across a list of corruption levels, and
writes a compact JSON. Used for the robustness-degradation curves (E6).
"""

import os
import sys
import json

import numpy as np
import torch
from sklearn.metrics import roc_auc_score, average_precision_score
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as cfgmod
from data import TestDataset, test_collate
from models import MILModel


def evaluate_level(model, loader, device):
    model.eval()
    scores = []
    with torch.no_grad():
        for xs, ts, _ in loader:
            for x, t in zip(xs, ts):
                x = x.unsqueeze(0).to(device)
                t = t.unsqueeze(0).to(device)
                _, diag = model(x, teacher=t)
                s = torch.sigmoid(diag["logits"])[0].cpu().numpy()
                scores.append(s.astype(np.float32))
    flat = np.repeat(np.concatenate(scores), 16)
    gt = loader.dataset.meta["gt"]
    n = min(len(flat), len(gt))
    return (float(roc_auc_score(gt[:n], flat[:n])),
            float(average_precision_score(gt[:n], flat[:n])))


def main():
    ap = argparse_setup()
    # Build a full config from the training parser defaults, then override with
    # only the eval-specific CLI values we care about.
    base = cfgmod.parser.parse_args([
        "--dataset", ap.dataset,
        "--arch", "linear",
    ])
    cfg = cfgmod.resolve(base)
    if ap.device is not None:
        cfg["device"] = ap.device
    device = torch.device(cfg["device"])
    ckpt = ap.checkpoint
    state = torch.load(ckpt, map_location="cpu", weights_only=False)
    saved_cfg = state["cfg"]
    for k in ["arch", "d_model", "hidden", "n_scales", "topk_ratio", "teacher_input",
              "residual_calib", "use_tau_stability", "const_tau", "dataset"]:
        cfg[k] = saved_cfg[k]

    model = MILModel(cfg).to(device)
    model.load_state_dict(state["model_state_dict"])

    levels = [float(x) for x in ap.levels.split(",")]
    mode = ap.mode
    rows = []
    for lev in levels:
        kw = dict(seed=int(cfg["seed"]) + 1000)
        if mode == "teacher":
            kw["teacher_noise"] = lev
        elif mode == "feature":
            kw["corruption"] = ap.corruption
            kw["level"] = lev
        ds = TestDataset(cfg, **kw)
        loader = DataLoader(ds, batch_size=1, shuffle=False, collate_fn=test_collate)
        auc, avg_p = evaluate_level(model, loader, device)
        rows.append({"level": lev, "auc": auc, "ap": avg_p})
        print(f"[{mode}={lev:.3f}] AUC={auc:.4f} AP={avg_p:.4f}")

    out = {"checkpoint": ckpt, "mode": mode, "corruption": ap.corruption,
           "levels": rows, "cfg": cfg}
    os.makedirs(cfg["out_dir"], exist_ok=True)
    name = f"robust_{ap.tag}_{mode}.json"
    with open(os.path.join(cfg["out_dir"], name), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print("saved", os.path.join(cfg["out_dir"], name))


def argparse_setup():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--tag", required=True)
    p.add_argument("--levels", default="0.0,0.1,0.2,0.3,0.4,0.5")
    p.add_argument("--mode", choices=["teacher", "feature"], default="teacher")
    p.add_argument("--corruption", default="none",
                   choices=["none", "gauss", "drop", "scale", "channel"])
    p.add_argument("--dataset", default="ucf")
    p.add_argument("--device", default=None)
    return p.parse_args()


if __name__ == "__main__":
    main()
