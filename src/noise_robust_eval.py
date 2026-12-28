"""Test-time feature-noise robustness evaluation of saved teacher-free checkpoints.

All compared models use the identical 512-d CLIP features, video-level MIL
objective, and official splits, with no external teacher. We inject Gaussian
noise of std sigma into the L2-normalized test features and measure the
frame-level AUC (UCF) / AP (XD) degradation curve. This isolates temporal
architecture robustness (official ncps LTCCell vs GRU / linear / Transformer).
"""

import os
import sys
import json
import argparse

import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score, average_precision_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as cfgmod
from data import TestDataset, test_collate
from models import MILModel
from ldvn_model import LDVN


def build_model(ckpt, device):
    cfg = ckpt["cfg"]
    sd = ckpt["model_state_dict"]
    # LDVN checkpoints carry LDVN-specific state dict keys.
    if any(k.startswith("dyn.") for k in sd):
        model = LDVN(cfg)
    else:
        model = MILModel(cfg)
    model.load_state_dict(sd)
    model.to(device).eval()
    return model


def evaluate(model, cfg, device, corruption, level, seed=0):
    ds = TestDataset(cfg, corruption=corruption, level=level, seed=seed,
                     teacher_noise=0.0)
    loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=0,
                        collate_fn=test_collate)
    scores = []
    with torch.no_grad():
        for xs, _teacher, _stems in loader:
            x = xs[0].unsqueeze(0).to(device, non_blocking=True)
            _, diag = model(x)
            s = torch.sigmoid(diag["logits"])[0].cpu().numpy()
            scores.append(s.astype(np.float32))
    flat = np.repeat(np.concatenate(scores), 16)
    gt = ds.meta["gt"]
    n = min(len(flat), len(gt))
    flat, gt = flat[:n], gt[:n]
    return float(roc_auc_score(gt, flat)), float(average_precision_score(gt, flat))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--dataset", default=None)
    ap.add_argument("--sigmas", default="0,0.05,0.1,0.2,0.3,0.5")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = ckpt["cfg"]
    ds = args.dataset or cfg["dataset"]
    cfg["dataset"] = ds
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = build_model(ckpt, device)

    sigmas = [float(x) for x in args.sigmas.split(",")]
    rows = []
    for s in sigmas:
        auc, apv = evaluate(model, cfg, device, "gauss", s, seed=0)
        rows.append({"sigma": s, "auc": auc, "ap": apv})
        print(f"[sigma={s:.2f}] AUC={auc:.4f} AP={apv:.4f}", flush=True)

    tag = args.tag or os.path.splitext(os.path.basename(args.checkpoint))[0][:40]
    out = {"checkpoint": os.path.basename(args.checkpoint), "dataset": ds,
           "tag": tag, "rows": rows,
           "clean_auc": rows[0]["auc"], "clean_ap": rows[0]["ap"]}
    out_dir = os.path.join(cfgmod.parser.get_default("out_dir"), "robust")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, f"noise_{ds}_{tag}.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print("[Saved]", os.path.join(out_dir, f"noise_{ds}_{tag}.json"))


if __name__ == "__main__":
    main()
