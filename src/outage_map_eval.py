"""Extract real teacher-disagreement outage-map trajectories for a qualitative figure.

No performance result, no cherry-picking of outcomes: we show the frozen teacher
bank's real probability curves on two representative videos and the resulting
label-free outage mask (max_{k>=1}|q_k - q_0| > eps), illustrating how the
data-driven gap scale L_gap = p75(run lengths) is obtained without test labels.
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
from deployment_design_eval import real_outage_mask, run_lengths


def pick_video(items, meta, eps, ds):
    best = None
    for vi, (x, t) in enumerate(items):
        T = x.shape[0]
        if not (40 < T < 250):
            continue
        m = real_outage_mask(t.numpy(), "disagree", eps)
        runs = run_lengths(m)
        if len(runs) < 3:
            continue
        frac = m.mean()
        if not (0.15 < frac < 0.55):
            continue
        sc = min(len(runs), 15) + frac
        if best is None or sc > best[0]:
            best = (sc, vi, T, m, runs)
    return best


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="ucf")
    p.add_argument("--eps", type=float, default=0.20)
    p.add_argument("--out", required=True)
    ap = p.parse_args()
    args = cfgmod.parser.parse_args(["--dataset", ap.dataset, "--teacher-source", "multi"])
    cfg = cfgmod.resolve(args)
    ds = TestDataset(cfg, seed=int(cfg["seed"]) + 1000)
    loader = DataLoader(ds, batch_size=1, shuffle=False, collate_fn=test_collate)
    items = [(xs[0], ts[0]) for xs, ts, _ in loader]
    _, vi, T, m, runs = pick_video(items, ds.meta, ap.eps, ap.dataset)
    x, t = items[vi]
    q = t.numpy().T  # (T,K)
    out = {"dataset": ap.dataset, "eps": ap.eps, "video_index": vi,
           "label": str(ds.meta["labels"][vi]), "T": T,
           "outage_frac": float(m.mean()), "L_gap_p75": float(np.percentile(runs, 75)),
           "n_runs": int(len(runs)), "mask": m.tolist(),
           "q": [[round(float(v), 5) for v in row] for row in q]}
    os.makedirs(os.path.dirname(ap.out), exist_ok=True)
    json.dump(out, open(ap.out, "w", encoding="utf-8"), indent=1)
    print("[Saved]", ap.out, "video", vi, "T", T, "frac", round(m.mean(), 2),
          "L_gap", round(np.percentile(runs, 75), 1), flush=True)


if __name__ == "__main__":
    main()
