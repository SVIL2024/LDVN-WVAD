"""Cross-teacher generalization evaluation.

Loads a trained UnifiedScorer checkpoint (trained with one teacher bank) and
evaluates it when the test-time teacher evidence stream is replaced by a
different frozen teacher family. This measures whether the learned residual
calibration + temporal backbone transfers to unseen teacher evidence quality,
with all backbones compared under the identical transfer.

Usage:
  python -u src/cross_teacher_eval.py --dataset ucf --ckpt <path> \
      --test-teacher reba|default|cbs15|dsanet|multi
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
from robust_eval_ldvn import build_model


def make_swapped_loader(train_cfg, test_teacher, device):
    """Build a test loader whose teacher stream comes from `test_teacher`."""
    cfg = dict(train_cfg)
    cfg["teacher_source"] = test_teacher
    cfg["n_teacher_channels"] = 4 if test_teacher == "multi" else 1
    ds = TestDataset(cfg)
    return DataLoader(ds, batch_size=1, shuffle=False, num_workers=0,
                      collate_fn=test_collate)


def evaluate(model, loader, device, K_model):
    model.eval()
    outs_all = []
    with torch.no_grad():
        for xs, ts, _ in loader:
            for x, t in zip(xs, ts):
                x = x.unsqueeze(0).to(device)
                t = t.unsqueeze(0).to(device)
                if t.dim() == 2:  # single-channel teacher -> (B,T,1)
                    t = t.unsqueeze(-1)
                # Adapt teacher channel count to what the model was trained on.
                if K_model > 1 and t.shape[-1] == 1:
                    t = t.expand(-1, -1, K_model)  # replicate single stream
                elif K_model == 1 and t.shape[-1] > 1:
                    t = t[..., :1]
                _, diag = model(x, teacher=t)
                outs_all.append(torch.sigmoid(diag["logits"])[0].cpu().numpy())
    flat = np.repeat(np.concatenate(outs_all), 16)
    gt = loader.dataset.meta["gt"]
    n = min(len(flat), len(gt))
    flat, gt = flat[:n], gt[:n]
    return float(roc_auc_score(gt, flat)), float(average_precision_score(gt, flat))


def main():
    args = cfgmod.parser.parse_args()
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    train_cfg = ckpt["cfg"]
    device = torch.device(train_cfg["device"] if torch.cuda.is_available() else "cpu")
    model, _ = build_model(ckpt, device)
    K_model = int(train_cfg.get("n_teacher_channels", 4))
    train_src = train_cfg.get("teacher_source", "multi")

    results = {"ckpt": args.ckpt, "train_teacher": train_src,
               "backbone": train_cfg.get("backbone"), "gate": train_cfg.get("gate_mode"),
               "dataset": train_cfg["dataset"], "transfer": {}}
    for tt in ["multi", "dsanet", "reba", "default", "cbs15"]:
        try:
            loader = make_swapped_loader(train_cfg, tt, device)
            auc, ap = evaluate(model, loader, device, K_model)
            results["transfer"][tt] = {"auc": auc, "ap": ap}
            print(f"test_teacher={tt:8s} AUC={auc:.4f} AP={ap:.4f}")
        except Exception as e:
            print(f"test_teacher={tt:8s} SKIP ({e})")
    # Compact tag to stay well under Windows' 260-char path limit for LDVN ckpts.
    stem = os.path.basename(args.ckpt).replace(".pth", "")
    if len(stem) > 60:
        stem = ("ldvn_l1_" + train_cfg["dataset"] + "_s" + str(train_cfg.get("seed", 234)))
    out = os.path.join(train_cfg["out_dir"], train_cfg["dataset"], "unified",
                       f"cross_teacher_{stem}.json")
    json.dump(results, open(out, "w"), indent=1)
    print("saved", out)


if __name__ == "__main__":
    main()
