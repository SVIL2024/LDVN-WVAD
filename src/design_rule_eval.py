"""Design-guiding validation of the bounded-state contraction guarantee.

The contraction bound derived in the paper,

    ||h'_{s+L} - h_{s+L}|| <= Delta_e (1 - rho^L) / (1 - rho) <= Delta_e / (1 - rho),
    tau_eff = -1 / ln(rho),   rho = sup_i alpha_i,

contains a design knob: for the official ncps LTCCell, alpha_i = c~_i/(c~_i+G_i)
with c~_i = softplus(c_{m,i}) * U / elapsed_time. Hence elapsed_time (Delta t)
monotonically controls rho and therefore tau_eff, WITHOUT retraining.

This yields a falsifiable DESIGN PRESCRIPTION rather than a post-hoc bound check:
  (i)  Tight contraction favors smaller rho (larger elapsed_time), since the
       deviation ceiling Delta_e/(1-rho) shrinks.
  (ii) Bridging a teacher blackout of gap length L_gap requires the state to
       retain reliable-neighbor evidence across the gap, i.e. tau_eff >= L_gap
       (rho >= exp(-1/L_gap)), so elapsed_time cannot be too large.
  => For a given expected gap length, choose elapsed_time so that tau_eff
     matches (not greatly exceeds nor falls below) the gap scale.

Empirical prediction (tested here): when the blackout block length L_gap grows,
the elapsed_time that maximizes robustness shifts toward smaller values (longer
tau_eff), and a setting whose tau_eff << L_gap loses the ability to bridge.

We sweep elapsed_time in {0.25,0.5,1.0,2.0,4.0} and blackout block lengths
blk in {2,6,16,32} segments at a MATCHED total blackout fraction (0.6), so only
the gap length varies. Clean accuracy is also recorded.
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
from ltc_bound_verify import cell_step_stats, model_step, softplus


def make_blackout_blocks(T, blk, frac, rng):
    """Boolean mask over T segments: ~frac of segments covered by contiguous
    blocks of length `blk` (placed at random, possibly overlapping)."""
    mask = np.zeros(T, dtype=bool)
    if blk <= 0 or frac <= 0:
        return mask
    nblk = max(1, int(round(frac * T / blk)))
    for _ in range(nblk):
        s = int(rng.integers(0, max(1, T - blk + 1)))
        mask[s:s + blk] = True
    return mask


def measure_rho_tau(model, loader, device, dt, max_videos=10):
    """Measure rho95 and tau_eff on clean trajectories for a given elapsed_time."""
    cell = model.dyn.cells[0]
    model.dyn.elapsed[0] = dt
    ct = softplus(cell._params["cm"]).new_full(
        (cell.state_size,), cell._ode_unfolds / dt)
    alphas = []
    n = 0
    with torch.no_grad():
        for xs, ts, _ in loader:
            if n >= max_videos:
                break
            n += 1
            x = xs[0].to(device)
            t = ts[0].to(device)
            v = torch.zeros(1, cell.state_size, device=device)
            for i in range(x.shape[0]):
                z, _ = model_step(model, x[i:i + 1], t[i:i + 1])
                v, a, _ = cell_step_stats(cell, z, v, ct)
                alphas.append(a.cpu().numpy())
    a = np.concatenate(alphas)
    rho95 = float(np.percentile(a, 95))
    tau = float(-1.0 / np.log(min(rho95, 0.9999)))
    return {"alpha_mean": float(a.mean()), "rho95": rho95,
            "tau_eff": tau, "n_videos": n}


def eval_scores(model, items, device, dt, blk_list, frac, seed):
    """Return {blk: concatenated frame-level score array} for all videos, and
    clean scores, at a given elapsed_time (no retraining)."""
    model.dyn.elapsed[0] = dt
    buckets = {blk: [] for blk in [0] + blk_list}  # 0 = clean
    with torch.no_grad():
        for vi, (x, t) in enumerate(items):
            T = x.shape[0]
            rng = np.random.default_rng(seed + vi)
            # Build batched corruption variants: clean + each blk length
            xs = [x] * (1 + len(blk_list))
            ts = [t]
            for blk in blk_list:
                m = torch.from_numpy(make_blackout_blocks(T, blk, frac, rng))
                tb = t.clone()
                tb[m] = 0.5
                ts.append(tb)
            xb = torch.stack(xs).to(device)          # (B,T,512)
            tb = torch.stack(ts).to(device)          # (B,T,K)
            _, diag = model(xb, teacher=tb)
            probs = torch.sigmoid(diag["logits"]).cpu().numpy()  # (B,T)
            for j, blk in enumerate([0] + blk_list):
                buckets[blk].append(np.repeat(probs[j], 16))
    return {blk: np.concatenate(v) for blk, v in buckets.items()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--dataset", default="ucf")
    p.add_argument("--tag", default="design_rule")
    p.add_argument("--elapsed", default="0.25,0.5,1.0,2.0,4.0")
    p.add_argument("--blks", default="2,6,16,32")
    p.add_argument("--frac", type=float, default=0.6)
    p.add_argument("--max-videos", type=int, default=120)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--device", default=None)
    ap = p.parse_args()

    device = torch.device(ap.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    state = torch.load(ap.checkpoint, map_location="cpu", weights_only=False)
    model, cfg = build_model(state, device)
    cfg["dataset"] = ap.dataset
    model.eval()
    ds = TestDataset(cfg, seed=int(cfg["seed"]) + 1000)
    loader = DataLoader(ds, batch_size=1, shuffle=False, collate_fn=test_collate)
    items = [(xs[0], ts[0]) for xs, ts, _ in loader]
    items = items[:ap.max_videos]
    gt = ds.meta["gt"]
    metric = "auc" if ap.dataset == "ucf" else "ap"

    elapsed_list = [float(x) for x in ap.elapsed.split(",")]
    blk_list = [int(x) for x in ap.blks.split(",")]

    def score(arr):
        n = min(len(arr), len(gt))
        a = float(roc_auc_score(gt[:n], arr[:n]))
        ap_v = float(average_precision_score(gt[:n], arr[:n]))
        return a, ap_v

    rows = []
    for dt in elapsed_list:
        th = measure_rho_tau(model, loader, device, dt)
        bucket = eval_scores(model, items, device, dt, blk_list, ap.frac, ap.seed)
        clean_auc, clean_ap = score(bucket[0])
        entry = {"elapsed": dt, **th,
                 "clean": {"auc": clean_auc, "ap": clean_ap},
                 "by_blk": {}}
        for blk in blk_list:
            a, ap_v = score(bucket[blk])
            entry["by_blk"][str(blk)] = {
                "auc": a, "ap": ap_v,
                "drop_auc": a - clean_auc, "drop_ap": ap_v - clean_ap}
        rows.append(entry)
        print(f"[dt={dt:.2f}] rho95={th['rho95']:.3f} tau_eff={th['tau_eff']:.2f} "
              f"clean={clean_auc if metric=='auc' else clean_ap:.4f} "
              + " ".join(f"blk{b}:{(entry['by_blk'][str(b)]['auc' if metric=='auc' else 'ap']):.4f}"
                         for b in blk_list), flush=True)

    out = {"checkpoint": os.path.basename(ap.checkpoint), "dataset": ap.dataset,
           "tag": ap.tag, "frac": ap.frac, "metric": metric,
           "n_videos": len(items), "elapsed": elapsed_list, "blks": blk_list,
           "rows": rows}
    out_dir = os.path.join(cfgmod.parser.get_default("out_dir"), "robust")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"design_rule_{ap.dataset}_{ap.tag}.json")
    json.dump(out, open(path, "w", encoding="utf-8"), indent=1)
    print("[Saved]", path)


if __name__ == "__main__":
    main()
