"""Same-protocol trainer for backbone / gate comparison under a fixed anchor.

All variants share: identical data, teacher bank, residual calibration, top-k
MIL BCE + frame-level distillation, optimizer, schedule, seed, and budget.
Only --backbone and --gate-mode (and explicitly noted options) differ.
"""

import os
import sys
import time
import json
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, average_precision_score
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as cfgmod
from data import make_loaders, test_collate, train_collate, val_collate
from unified_model import UnifiedScorer


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def evaluate(model, loader, device, smooth=0):
    model.eval()
    all_scores = []
    with torch.no_grad():
        for xs, ts, _ in loader:
            outs = []
            for x, t in zip(xs, ts):
                x = x.unsqueeze(0).to(device, non_blocking=True)
                t = t.unsqueeze(0).to(device, non_blocking=True)
                _, diag = model(x, teacher=t)
                s = torch.sigmoid(diag["logits"])[0].cpu().numpy()
                if smooth and smooth > 1:
                    k = np.ones(smooth, dtype=np.float32) / smooth
                    s = np.convolve(s, k, mode="same")
                outs.append(s.astype(np.float32))
            all_scores.append(np.concatenate(outs))
    flat = np.repeat(np.concatenate(all_scores), 16)
    gt = loader.dataset.meta["gt"]
    n = min(len(flat), len(gt))
    flat, gt = flat[:n], gt[:n]
    return float(roc_auc_score(gt, flat)), float(average_precision_score(gt, flat))


def evaluate_val(model, loader, device):
    model.eval()
    scores, labels = [], []
    with torch.no_grad():
        for x, t, y, mask, _ in loader:
            x = x.to(device, non_blocking=True)
            t = t.to(device, non_blocking=True)
            _, diag = model(x, teacher=t)
            s = torch.sigmoid(diag["logits"])[0].cpu().numpy()
            n = int(mask.sum().item())
            scores.append(s[:n].astype(np.float32))
            labels.append(np.full(n, float(y.item()), dtype=np.float32))
    flat = np.concatenate(scores)
    gt = np.concatenate(labels)
    return float(roc_auc_score(gt, flat)), float(average_precision_score(gt, flat))


def main():
    args = cfgmod.parser.parse_args()
    cfg = cfgmod.resolve(args)
    set_seed(int(cfg["seed"]))
    device = torch.device(cfg["device"])
    model = UnifiedScorer(cfg).to(device)
    msel = cfg.get("model_select", "test")
    if msel == "val":
        tr, val, te = make_loaders(cfg, split_val=True)
        val_loader = DataLoader(val, batch_size=1, shuffle=False,
                                num_workers=0, collate_fn=val_collate)
    else:
        tr, te = make_loaders(cfg)
        val_loader = None
    tr_loader = DataLoader(tr, batch_size=int(cfg["batch_size"]), shuffle=True,
                           num_workers=0, collate_fn=train_collate,
                           pin_memory=(device.type == "cuda"))
    te_loader = DataLoader(te, batch_size=1, shuffle=False,
                           num_workers=0, collate_fn=test_collate)
    gate_params = [model.aux_gate_logits] if getattr(model, "aux_gate_logits", None) is not None else []
    body_params = [p for p in model.parameters() if all(p is not g for g in gate_params)]
    opt = torch.optim.AdamW(
        [{"params": body_params, "lr": float(cfg["lr"])}] +
        ([{"params": gate_params, "lr": float(cfg.get("gate_lr", 1.5e-2))}] if gate_params else []),
        weight_decay=float(cfg["weight_decay"]))
    sched = torch.optim.lr_scheduler.MultiStepLR(
        opt, milestones=cfg["scheduler_milestones"], gamma=float(cfg["scheduler_rate"]))

    tag = f"{cfg['tag']}_{cfg.get('backbone', 'ltc_ncp')}"
    backbone = cfg.get("backbone", "ltc_ncp")
    gate = cfg.get("gate_mode", "consensus")
    out_dir = os.path.join(cfg["out_dir"], cfg["dataset"], "unified")
    os.makedirs(out_dir, exist_ok=True)
    log_path = os.path.join(out_dir, f"{cfg['dataset']}_{tag}.log")

    lines = [f"[Config] {backbone} gate={gate} sigma={cfg.get('gate_sigma')} "
             f"adaptive_elapsed={cfg.get('adaptive_elapsed')} frame_lambda={cfg['frame_lambda']} "
             f"teacher_source={cfg.get('teacher_source')} params={sum(p.numel() for p in model.parameters())}"]
    best = -1.0; best_auc = best_ap = 0.0; best_epoch = -1; best_path = None
    patience = 0
    metric_key = "auc" if cfg["dataset"] == "ucf" else "ap"
    n_epochs = int(cfg.get("fixed_epochs")) if msel == "fixed" else int(cfg["epochs"])
    for epoch in range(1, n_epochs + 1):
        t0 = time.time()
        model.train()
        tot = v_acc = f_acc = 0.0; nb = 0
        for x, teacher, teacher_in, y, valid, mask, _ in tr_loader:
            x = x.to(device, non_blocking=True)
            teacher = teacher.to(device, non_blocking=True)       # clean target
            teacher_in = teacher_in.to(device, non_blocking=True) # input (may be noisy)
            y = y.to(device, non_blocking=True)
            valid = valid.to(device, non_blocking=True)
            mask = mask.to(device, non_blocking=True)
            bag, diag = model(x, teacher=teacher_in)
            logits = diag["logits"]
            v_loss = F.binary_cross_entropy_with_logits(bag, y)
            w = valid[:, None] * mask
            t_target = teacher[..., 0] if teacher.dim() == 3 else teacher
            fmap = F.binary_cross_entropy_with_logits(logits, t_target, reduction="none")
            f_loss = (fmap * w).sum() / w.sum().clamp(min=1.0)
            loss = v_loss + float(cfg["frame_lambda"]) * f_loss
            gate_l1 = float(cfg.get("gate_l1", 0.0))
            if gate_l1 > 0 and getattr(model, "aux_gate_logits", None) is not None:
                loss = loss + gate_l1 * torch.sigmoid(model.aux_gate_logits).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), float(cfg["grad_clip"]))
            opt.step()
            tot += float(loss.detach()); v_acc += float(v_loss.detach()); f_acc += float(f_loss.detach())
            nb += 1
        sched.step()
        if msel == "fixed":
            best_path = os.path.join(out_dir, f"{tag}_final_e{epoch}.pth")
            torch.save({"model_state_dict": model.state_dict(), "cfg": cfg,
                        "auc": 0.0, "ap": 0.0, "epoch": epoch}, best_path)
            lines.append(f"[Epoch {epoch}/{n_epochs} | {time.time()-t0:.1f}s] "
                         f"loss:{tot/max(nb,1):.4f} v:{v_acc/max(nb,1):.4f} f:{f_acc/max(nb,1):.4f} "
                         "(no test inspection)")
            best_epoch = epoch
        else:
            if msel == "val":
                auc, ap = evaluate_val(model, val_loader, device)
            else:
                auc, ap = evaluate(model, te_loader, device, int(cfg["smooth"]))
            metric = auc if metric_key == "auc" else ap
            line = (f"[Epoch {epoch}/{cfg['epochs']} | {time.time()-t0:.1f}s] "
                    f"loss:{tot/max(nb,1):.4f} v:{v_acc/max(nb,1):.4f} f:{f_acc/max(nb,1):.4f} | "
                    f"{'val' if msel=='val' else 'test'} AUC:{auc:.4f} AP:{ap:.4f} | "
                    f"BEST {metric_key}:{best:.4f}(e{best_epoch})")
            lines.append(line)
            if metric > best + float(cfg["early_stop_min_delta"]):
                best = metric; best_auc, best_ap, best_epoch = auc, ap, epoch; patience = 0
                if best_path and os.path.exists(best_path):
                    try: os.remove(best_path)
                    except OSError: pass
                best_path = os.path.join(out_dir, f"{tag}_auc{auc:.4f}_ap{ap:.4f}_e{epoch}.pth")
                torch.save({"model_state_dict": model.state_dict(), "cfg": cfg,
                            "auc": auc, "ap": ap, "epoch": epoch}, best_path)
            else:
                patience += 1
                if patience >= int(cfg["early_stop_patience"]):
                    lines.append(f"[EarlyStop] patience {patience}; best {metric_key}={best:.4f} e{best_epoch}")
                    break
    if msel in ("fixed", "val") and best_path is not None:
        sd = torch.load(best_path, map_location=device, weights_only=False)
        model.load_state_dict(sd["model_state_dict"])
        auc, ap = evaluate(model, te_loader, device, int(cfg["smooth"]))
        best_auc, best_ap = auc, ap
        best = auc if metric_key == "auc" else ap
        lines.append(f"[FinalTest] single evaluation of selected checkpoint: "
                     f"AUC={auc:.4f} AP={ap:.4f} (epoch {best_epoch})")
    lines.append(f"[Best] {metric_key}={best:.4f} AUC={best_auc:.4f} AP={best_ap:.4f} e{best_epoch} "
                 f"path={best_path}")
    with open(log_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines[-8:]))
    json.dump({"backbone": backbone, "gate": gate, "best_auc": best_auc,
               "best_ap": best_ap, "best_epoch": best_epoch, "best_path": best_path,
               "params": sum(p.numel() for p in model.parameters()), "cfg": cfg},
              open(os.path.join(out_dir, f"{cfg['dataset']}_{tag}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
