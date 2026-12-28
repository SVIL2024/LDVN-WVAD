"""Structured teacher-evidence corruption robustness evaluation.

Unlike additive Gaussian noise (which enters the residual anchor logit(q_anchor)
directly and leaves little room for the temporal backbone to compensate), these
corruptions probe the backbone's ability to integrate reliable CLIP evidence and
temporal context when the frozen teacher stream is structurally degraded:

  blackout : contiguous blocks of the teacher stream are set to 0.5 (missing /
             uninformative evidence; logit(0.5) = 0 so the backbone's residual
             delta must carry those segments).
  decay    : graded teacher-confidence erosion under domain shift / low light /
             occlusion: q <- (1 - level) * q + level * 0.5 on every segment, so
             the anchor logit(logit(q)) shrinks continuously toward 0 and the
             backbone carries an increasing share of the score. A smooth,
             deployment-realistic analogue of hard blackout.
  burst    : short contiguous false-alarm spikes injected into the teacher.
  shift    : circular temporal misalignment of the teacher stream vs. features.
  flip     : teacher probability inverted on contiguous blocks.
  gauss    : additive Gaussian noise (baseline, for comparison).

All backbones are evaluated with the identical corruptions and fixed seed so the
comparison isolates the temporal operator.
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
from robust_eval_ldvn import build_model


def corrupt_teacher(t, kind, level, rng):
    """t: (1, L, K) tensor (anchor = channel 0). Returns corrupted tensor."""
    if kind == "none" or level <= 0:
        return t
    y = t.clone()
    L = y.shape[1]
    if kind == "gauss":
        y = torch.clamp(y + level * torch.randn_like(y), 1e-4, 1 - 1e-4)
    elif kind == "blackout":
        # Fraction `level` of segments (in contiguous blocks) lose teacher evidence.
        blk = max(2, int(0.04 * L))
        nblk = max(1, int(round(level * L / blk)))
        mask = torch.zeros(L, dtype=torch.bool)
        for _ in range(nblk):
            s = int(rng.integers(0, max(1, L - blk + 1)))
            mask[s:s + blk] = True
        y[:, mask, :] = 0.5
    elif kind == "decay":
        # Graded confidence erosion: continuously shrink every teacher channel
        # toward the uninformative 0.5, so the residual anchor logit(q) decays
        # smoothly to 0 as level -> 1 (models domain shift / low-light / occlusion).
        y = (1.0 - float(level)) * y + float(level) * 0.5
    elif kind == "burst":
        # False-alarm spikes: set blocks to high anomaly score (~0.98).
        blk = max(2, int(0.03 * L))
        nblk = max(1, int(round(level * L / blk)))
        for _ in range(nblk):
            s = int(rng.integers(0, max(1, L - blk + 1)))
            y[:, s:s + blk, 0] = 0.98
    elif kind == "shift":
        # Circular temporal shift of the teacher stream relative to CLIP features.
        d = int(round(level * max(1, L // 4)))
        if d > 0:
            y = torch.roll(y, shifts=d, dims=1)
    elif kind == "flip":
        blk = max(2, int(0.05 * L))
        nblk = max(1, int(round(level * L / blk)))
        for _ in range(nblk):
            s = int(rng.integers(0, max(1, L - blk + 1)))
            y[:, s:s + blk, :] = 1.0 - y[:, s:s + blk, :]
    return y


def evaluate(model, loader, device, kind, level, seed=0):
    model.eval()
    rng = np.random.default_rng(seed)
    scores = []
    with torch.no_grad():
        for xs, ts, _ in loader:
            for x, t in zip(xs, ts):
                x = x.unsqueeze(0).to(device)
                t = t.unsqueeze(0).to(device)
                t = corrupt_teacher(t, kind, level, rng)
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
    p.add_argument("--dataset", default="ucf")
    p.add_argument("--corrupt", default="blackout")
    p.add_argument("--levels", default="0.0,0.1,0.2,0.3,0.4,0.5")
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--device", default=None)
    ap = p.parse_args()

    state = torch.load(ap.checkpoint, map_location="cpu", weights_only=False)
    device = torch.device(ap.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model, cfg = build_model(state, device)
    cfg["dataset"] = ap.dataset
    ds = TestDataset(cfg, seed=int(cfg["seed"]) + 1000)
    loader = DataLoader(ds, batch_size=1, shuffle=False, collate_fn=test_collate)

    rows = []
    for lev in [float(x) for x in ap.levels.split(",")]:
        auc, avg_p = evaluate(model, loader, device, ap.corrupt, lev, ap.seed)
        rows.append({"level": lev, "auc": auc, "ap": avg_p})
        print(f"[{ap.corrupt}={lev:.2f}] AUC={auc:.4f} AP={avg_p:.4f}", flush=True)

    backbone = cfg.get("backbone", "ltc_ncp" if any(k.startswith("temporal.") for k in state["model_state_dict"]) else "ldvn")
    out = {"checkpoint": os.path.basename(ap.checkpoint), "tag": ap.tag,
           "dataset": ap.dataset, "corrupt": ap.corrupt, "backbone": backbone,
           "levels": rows}
    out_dir = os.path.join(cfgmod.parser.get_default("out_dir"), "robust")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"struct_{ap.corrupt}_{ap.dataset}_{ap.tag}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print("[Saved]", path)


if __name__ == "__main__":
    main()
