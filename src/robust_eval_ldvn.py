"""Teacher-noise robustness evaluation for teacher-anchored checkpoints.

Supports both the official-ncps LDVN (LTCCell + AutoNCP) and the plain MILModel
baselines. Injects Gaussian noise into the teacher INPUT probability stream at
test time while the frame-level GT is unchanged, and measures AUC/AP degradation.
"""

import os
import sys
import json
import argparse

import numpy as np
import torch
from sklearn.metrics import roc_auc_score, average_precision_score
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as cfgmod
from data import TestDataset, test_collate
from models import MILModel
from ldvn_model import LDVN
from unified_model import UnifiedScorer


def build_model(state, device):
    cfg = state["cfg"]
    sd = state["model_state_dict"]
    if any(k.startswith("dyn.") for k in sd):
        model = LDVN(cfg)
    elif any(k.startswith("temporal.") for k in sd) or "proj.0.weight" in sd:
        model = UnifiedScorer(cfg)
    else:
        model = MILModel(cfg)
    model.load_state_dict(sd)
    model.to(device).eval()
    return model, cfg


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
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--tag", required=True)
    p.add_argument("--levels", default="0.0,0.1,0.2,0.3,0.4,0.5")
    p.add_argument("--dataset", default="ucf")
    p.add_argument("--device", default=None)
    ap = p.parse_args()

    state = torch.load(ap.checkpoint, map_location="cpu", weights_only=False)
    device = torch.device(ap.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model, cfg = build_model(state, device)
    cfg["dataset"] = ap.dataset

    rows = []
    for lev in [float(x) for x in ap.levels.split(",")]:
        ds = TestDataset(cfg, teacher_noise=lev, seed=int(cfg["seed"]) + 1000)
        loader = DataLoader(ds, batch_size=1, shuffle=False, collate_fn=test_collate)
        auc, avg_p = evaluate_level(model, loader, device)
        rows.append({"level": lev, "auc": auc, "ap": avg_p})
        print(f"[teacher_noise={lev:.2f}] AUC={auc:.4f} AP={avg_p:.4f}", flush=True)

    out = {"checkpoint": os.path.basename(ap.checkpoint), "tag": ap.tag,
           "dataset": ap.dataset, "levels": rows}
    out_dir = os.path.join(cfgmod.parser.get_default("out_dir"), "robust")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"teachernoise_{ap.dataset}_{ap.tag}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print("[Saved]", path)


if __name__ == "__main__":
    main()
