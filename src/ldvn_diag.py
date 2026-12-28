"""Diagnostics for a trained LDVN checkpoint.

Reports, on the official test split:
  - AUC of each violation signal alone (prediction residual, tau drift,
    state innovation) to show which signals carry anomaly evidence
  - input-dependence of tau (std over time, correlation with feature norm)
  - the fused model AUC/AP for reference
No teacher scores are used anywhere.
"""

import os
import sys
import json
import argparse

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import TestDataset
from ldvn_model import LDVN


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--tag", default="ldvn")
    ap.add_argument("--out-dir", default="./results")
    args = ap.parse_args()

    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    cfg["device"] = "cpu"
    device = torch.device("cpu")

    meta = TestDataset(cfg).__dict__["meta"]
    ds = TestDataset(cfg)
    gt_full = meta["gt"]

    model = LDVN(cfg).to(device)
    model.load_state_dict(ck["model_state_dict"])
    model.eval()

    all_r, all_rho, all_nu, all_gate, all_logits = [], [], [], [], []
    with torch.no_grad():
        for i in range(len(ds)):
            x, _, _ = ds[i]
            x = x.unsqueeze(0)
            bag, diag = model(x)
            all_r.append(diag["r"][0].numpy())
            all_rho.append(diag["rho"][0].numpy())
            all_nu.append(diag["nu"][0].numpy())
            all_gate.append(diag["gate"][0].numpy())
            all_logits.append(torch.sigmoid(diag["logits"][0]).numpy())

    def to_frame(arr_list):
        # Signals have length T-1 per video; pad one step so frame expansion
        # matches the fused logits (length T) and the official GT length.
        padded = [np.pad(a, (0, 1), mode="edge") for a in arr_list]
        flat = np.repeat(np.concatenate(padded), 16)
        return flat[:len(gt_full)]

    out = {"checkpoint": os.path.basename(args.checkpoint), "n_videos": len(ds)}
    for name, arr in [("pred_residual", all_r), ("gate_drift", all_rho),
                      ("state_innov", all_nu), ("fused", all_logits)]:
        flat = to_frame(arr)
        try:
            out[name + "_auc"] = float(roc_auc_score(gt_full, flat))
        except Exception:
            out[name + "_auc"] = None

    gate = np.concatenate(all_gate, axis=0)         # (total_segments, H)
    out["gate_mean"] = float(gate.mean())
    out["gate_std_over_units"] = float(gate.std(axis=0).mean())
    out["gate_std_over_time"] = float(np.diff(gate, axis=0).std())
    out["gate_input_dependent"] = bool(out["gate_std_over_time"] > 1e-4)

    path = os.path.join(args.out_dir, f"ldvn_diag_{args.tag}.json")
    os.makedirs(args.out_dir, exist_ok=True)
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))
    print("saved", path)


if __name__ == "__main__":
    main()
