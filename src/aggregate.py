"""Aggregate all result JSONs into one comparison table (no teacher needed)."""

import os
import json
import glob

ROOT = "./results"


def load(p):
    try:
        with open(p) as f:
            return json.load(f)
    except Exception:
        return None


def main():
    rows = []
    for ds in ["ucf", "xd"]:
        for p in sorted(glob.glob(os.path.join(ROOT, ds, "*.json"))):
            d = load(p)
            if not d or "best_auc" not in d:
                continue
            cfg = d.get("cfg", {})
            rows.append({
                "ds": ds,
                "arch": cfg.get("arch"),
                "tag": os.path.basename(p).replace(".json", ""),
                "auc": d.get("best_auc"),
                "ap": d.get("best_ap"),
                "epoch": d.get("best_epoch"),
                "params": d.get("params"),
                "teacher": cfg.get("teacher_input"),
                "td": cfg.get("use_tau_drift"),
                "si": cfg.get("use_state_innov"),
                "fl": cfg.get("forecast_lambda"),
            })
    hdr = f"{'ds':4} {'arch':12} {'tag':26} {'AUC':>7} {'AP':>7} {'ep':>3} {'params':>8} {'tchr':>4} {'td':>3} {'si':>3} {'fl':>5}"
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        print(f"{r['ds']:4} {str(r['arch']):12} {r['tag'][:26]:26} "
              f"{r['auc']:7.4f} {r['ap']:7.4f} {r['epoch']:3d} {r['params']:8d} "
              f"{str(r['teacher'])[:4]:>4} {str(r['td'])[:3]:>3} {str(r['si'])[:3]:>3} {str(r['fl']):>5}")


if __name__ == "__main__":
    main()
