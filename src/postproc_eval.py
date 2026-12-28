"""Post-hoc evaluation of a saved teacher-anchored LDVN checkpoint.

Computes frame-level AUC/AP for (a) raw model scores, (b) temporal smoothing
windows, (c) logit-space / rank-space fusion with the frozen teacher, and
(d) multi-checkpoint score averaging when several --checkpoint paths are given.
All numbers are on the official test split; diagnostic sweeps are reported as
post-hoc calibration, not as a model-selection claim.
"""

import os
import sys
import argparse

import numpy as np
import torch
from sklearn.metrics import roc_auc_score, average_precision_score
from scipy.stats import rankdata

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as cfgmod
from data import make_loaders, test_collate
from ldvn_model import LDVN


def get_scores(ckpt_path, cfg, smooth=0):
    d = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    c = dict(d["cfg"])
    c["device"] = cfg["device"]
    model = LDVN(c).to(cfg["device"])
    model.load_state_dict(d["model_state_dict"])
    model.eval()
    te = make_loaders(c)[1]
    te_loader = torch.utils.data.DataLoader(te, batch_size=1, shuffle=False,
                                            num_workers=0, collate_fn=test_collate)
    out, teach = [], []
    with torch.no_grad():
        for xs, ts, _ in te_loader:
            for x, t in zip(xs, ts):
                x = x.unsqueeze(0).to(cfg["device"], non_blocking=True)
                t = t.unsqueeze(0).to(cfg["device"], non_blocking=True)
                _, diag = model(x, teacher=t)
                s = torch.sigmoid(diag["logits"])[0].cpu().numpy()
                out.append(s.astype(np.float32))
                tv = t[0].cpu().numpy().astype(np.float32)
                teach.append(tv[:, 0] if tv.ndim == 2 else tv)  # anchor channel
    return np.concatenate(out), np.concatenate(teach), te.meta["gt"]


def frame_expand(seg_scores):
    return np.repeat(seg_scores, 16)


def smooth_scores(s, k):
    if k <= 1:
        return s
    return np.convolve(s, np.ones(k, dtype=np.float32) / k, mode="same")


def rank01(v):
    return (rankdata(v) - 0.5) / len(v)


def logit(v, eps=1e-4):
    v = np.clip(v, eps, 1 - eps)
    return np.log(v / (1 - v))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", nargs="+", required=True)
    ap.add_argument("--tag", default="pp")
    args = ap.parse_args()

    base = cfgmod.parser.parse_args(["--dataset", "ucf"])
    cfg = cfgmod.resolve(base)

    all_s, all_t, gt = [], [], None
    for ck in args.checkpoint:
        s, t, gt = get_scores(ck, cfg)
        all_s.append(s)
        all_t.append(t)
    s = np.mean(all_s, axis=0)
    t = all_t[0]
    f = frame_expand(s)
    q = frame_expand(t)
    print(f"=== {args.tag}: n_ckpt={len(args.checkpoint)} ===")
    print(f"raw       AUC={roc_auc_score(gt, f):.4f} AP={average_precision_score(gt, f):.4f}")
    print(f"teacher   AUC={roc_auc_score(gt, q):.4f} AP={average_precision_score(gt, q):.4f}")
    for k in [3, 5, 7, 11, 15, 21, 31]:
        fs = smooth_scores(f, k)
        print(f"smooth{k:<3d} AUC={roc_auc_score(gt, fs):.4f} AP={average_precision_score(gt, fs):.4f}")
    for a in [0.2, 0.4, 0.6, 0.8]:
        fl = (1 - a) * logit(f) + a * logit(q)
        fr = (1 - a) * rank01(f) + a * rank01(q)
        print(f"logit a={a:.1f} AUC={roc_auc_score(gt, fl):.4f} AP={average_precision_score(gt, fl):.4f}"
              f" | rank a={a:.1f} AUC={roc_auc_score(gt, fr):.4f} AP={average_precision_score(gt, fr):.4f}")


if __name__ == "__main__":
    main()
