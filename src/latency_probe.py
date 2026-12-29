"""Same-hardware inference latency and parameter count for all backbones.

Loads each checkpoint via robust_eval_ldvn.build_model, warms up on CUDA, then
times forward passes over the full official test split (batch size 1, matching
the evaluation harness). Reports mean ms per video and parameter count.
"""
import os
import sys
import json
import time
import argparse

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as cfgmod
from data import TestDataset, test_collate
from robust_eval_ldvn import build_model

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="ucf")
    p.add_argument("--max-videos", type=int, default=0, help="0 = full test split")
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--device", default=None)
    ap = p.parse_args()

    device = torch.device(ap.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    ds_name = ap.dataset
    res = os.path.join(ROOT, "results")

    # (label, json path)
    jobs = [
        ("Linear", os.path.join(res, ds_name, "unified", f"{ds_name}_l1cmp_fair_tn005_linear.json")),
        ("GRU", os.path.join(res, ds_name, "unified", f"{ds_name}_l1cmp_fair_tn005_gru.json")),
        ("LSTM", os.path.join(res, ds_name, "unified", f"{ds_name}_l1cmp_fair_tn005_lstm.json")),
        ("GRU (bounded)", os.path.join(res, ds_name, "unified", f"{ds_name}_l1cmp_fair_tn005_gru_bounded.json")),
        ("Transformer", os.path.join(res, ds_name, "unified", f"{ds_name}_l1cmp_fair_tn005_transformer.json")),
        ("Liquid (same protocol)", os.path.join(res, ds_name, "unified", f"{ds_name}_l1cmp_fair_tn005_ltc_ncp.json")),
        ("LDVN (liquid)", os.path.join(res, ds_name, f"{ds_name}_ldvn_ta_unified_l1_tn005.json")),
    ]

    out = {"dataset": ds_name, "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
           "batch_size": 1, "rows": []}

    for label, jp in jobs:
        if not os.path.exists(jp):
            print(f"[SKIP] {label}: missing {jp}", flush=True)
            continue
        ck = json.load(open(jp, encoding="utf-8"))["best_path"]
        state = torch.load(ck, map_location="cpu", weights_only=False)
        model, cfg = build_model(state, device)
        cfg["dataset"] = ds_name
        ds = TestDataset(cfg, seed=int(cfg["seed"]) + 1000)
        n = len(ds) if ap.max_videos <= 0 else min(ap.max_videos, len(ds))
        loader = DataLoader(ds, batch_size=1, shuffle=False, collate_fn=test_collate)
        params = sum(p.numel() for p in model.parameters())

        # warmup
        model.eval()
        with torch.no_grad():
            for i, (xs, ts, _) in enumerate(loader):
                if i >= ap.warmup:
                    break
                x = xs[0].unsqueeze(0).to(device)
                t = ts[0].unsqueeze(0).to(device)
                _, _ = model(x, teacher=t)
                if device.type == "cuda":
                    torch.cuda.synchronize()

        # timed pass
        t0 = time.perf_counter()
        cnt = 0
        with torch.no_grad():
            for i, (xs, ts, _) in enumerate(loader):
                if i >= n:
                    break
                x = xs[0].unsqueeze(0).to(device)
                t = ts[0].unsqueeze(0).to(device)
                _, _ = model(x, teacher=t)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                cnt += 1
        dt = (time.perf_counter() - t0) * 1000.0
        ms = dt / cnt
        row = {"backbone": label, "params": params, "videos": cnt, "ms_per_video": round(ms, 3)}
        out["rows"].append(row)
        print(f"[{label}] params={params} videos={cnt} ms/video={ms:.3f}", flush=True)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    op = os.path.join(res, "robust", f"latency_{ds_name}.json")
    with open(op, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print("[Saved]", op, flush=True)


if __name__ == "__main__":
    main()
