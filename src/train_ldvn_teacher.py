"""Training entry point for teacher-anchored LDVN (performance-oriented).

Official ncps LNN dynamics (LTCCell + AutoNCP) with strong supervision:
  - teacher score as an extra input channel,
  - residual calibration logit(q_t) + delta (zero-init delta),
  - frame-level distillation against the frozen teacher on valid videos,
  - video-level MIL BCE,
  - optional normal-video next-feature forecasting (LDVN self-supervision).

This deliberately relaxes the earlier strict teacher-free constraint in order
to maximise frame-level AUC (UCF) / AP (XD) while keeping the LNN as the
temporal backbone.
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
from ldvn_model import LDVN


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def ckpt_name(cfg, auc, ap, epoch):
    short = {"dataset": "d", "arch": "a", "T": "T", "hidden": "h", "n_scales": "ns",
             "d_model": "dm", "topk_ratio": "tk", "lr": "lr", "batch_size": "bs",
             "weight_decay": "wd", "seed": "s", "video_lambda": "vl",
             "frame_lambda": "fl", "use_tau_drift": "td", "use_state_innov": "si",
             "const_tau": "ct", "epochs": "ep", "lnn_cell": "lc",
             "lnn_wiring": "lw", "lnn_scales": "ls", "cfc_mode": "cm",
             "backbone_units": "bu", "ode_unfolds": "ou", "teacher_source": "tsrc",
             "n_teacher_channels": "ntc", "teacher_gate": "tg", "gate_init": "gi",
             "gate_l1": "gl"}
    parts = []
    for k, v in cfg.items():
        if k in short:
            vv = ("1" if v else "0") if isinstance(v, bool) else v
            parts.append(f"{short[k]}={vv}")
    return f"{cfg['dataset'].upper()}_auc{auc:.4f}_ap{ap:.4f}_e{epoch}_" + "_".join(parts) + ".pth"


def evaluate(model, loader, cfg, device, smooth=0):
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
    """Evaluate on internal validation split (video-level label broadcast to frames)."""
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


def train_one(cfg, log_lines):
    set_seed(int(cfg["seed"]))
    device = torch.device(cfg["device"])
    run_dir = os.path.join(cfg["out_dir"], cfg["dataset"])
    os.makedirs(run_dir, exist_ok=True)
    msel = cfg.get("model_select", "test")
    if msel == "val":
        tr, val, te = make_loaders(cfg, split_val=True)
        val_loader = DataLoader(val, batch_size=1, shuffle=False,
                                num_workers=0, collate_fn=val_collate)
        log_lines.append(f"[ModelSelect] val: {len(val)} internal-val videos "
                         f"({cfg.get('val_ratio')} of official train) held out")
    else:
        tr, te = make_loaders(cfg)
        val_loader = None
    tr_loader = DataLoader(tr, batch_size=int(cfg["batch_size"]), shuffle=True,
                           num_workers=0, collate_fn=train_collate,
                           pin_memory=(device.type == "cuda"))
    te_loader = DataLoader(te, batch_size=1, shuffle=False,
                           num_workers=0, collate_fn=test_collate)
    if msel == "fixed":
        log_lines.append(f"[ModelSelect] fixed: {cfg.get('fixed_epochs')} epochs, "
                         "no test-set inspection; final-epoch weights used")

    model = LDVN(cfg).to(device)
    param_groups = [{"params": [p for n, p in model.named_parameters()
                                if n != "aux_gate_logits"], "lr": float(cfg["lr"])}]
    if hasattr(model, "aux_gate_logits") and model.aux_gate_logits is not None:
        param_groups.append({"params": [model.aux_gate_logits],
                             "lr": float(cfg.get("gate_lr", 1e-2)), "weight_decay": 0.0})
    opt = torch.optim.AdamW(param_groups, weight_decay=float(cfg["weight_decay"]))
    sched = torch.optim.lr_scheduler.MultiStepLR(
        opt, milestones=cfg["scheduler_milestones"], gamma=float(cfg["scheduler_rate"]))

    log_lines.append(f"[RunCommand] python -u src/train_ldvn_teacher.py --dataset={cfg['dataset']} "
                     f"--tag={cfg['tag']} T={cfg['T']} fl={cfg['frame_lambda']} "
                     f"cell={cfg.get('lnn_cell')} wiring={cfg.get('lnn_wiring')} "
                     f"teacher_source={cfg.get('teacher_source')}")
    log_lines.append("[Launch] teacher-anchored LDVN (official ncps), no residual teacher-free constraint")
    log_lines.append(f"[Params] total={sum(p.numel() for p in model.parameters())}")

    best = -1.0
    best_auc = best_ap = 0.0
    best_epoch = -1
    best_path = None
    patience = 0
    history = []

    n_epochs = int(cfg.get("fixed_epochs")) if msel == "fixed" else int(cfg["epochs"])
    for epoch in range(1, n_epochs + 1):
        t0 = time.time()
        model.train()
        tot_loss = tot_v = tot_f = tot_fc = 0.0
        nb = 0
        for x, teacher, teacher_in, y, valid, mask, _ in tr_loader:
            x = x.to(device, non_blocking=True)
            teacher = teacher.to(device, non_blocking=True)
            teacher_in = teacher_in.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            valid = valid.to(device, non_blocking=True)
            mask = mask.to(device, non_blocking=True)
            bag, diag = model(x, teacher=teacher_in)
            logits = diag["logits"]

            v_loss = F.binary_cross_entropy_with_logits(bag, y)

            w = valid[:, None] * mask
            t_target = teacher[:, :, 0] if teacher.dim() == 3 else teacher
            fmap = F.binary_cross_entropy_with_logits(logits, t_target, reduction="none")
            f_loss = (fmap * w).sum() / w.sum().clamp(min=1.0)

            # Optional normal-video next-feature forecasting (LDVN self-supervision).
            fl = float(cfg.get("forecast_lambda", 0.0))
            if fl > 0:
                r = diag["r"]
                wf = mask[:, 1:] * (1.0 - y).unsqueeze(-1)
                fc_loss = (r * wf).sum() / wf.sum().clamp(min=1.0)
            else:
                fc_loss = torch.zeros((), device=device)

            gl1 = float(cfg.get("gate_l1", 0.0))
            gate_pen = (torch.sigmoid(model.aux_gate_logits).mean()
                        if (gl1 > 0 and hasattr(model, "aux_gate_logits")
                            and model.aux_gate_logits is not None)
                        else torch.zeros((), device=device))
            loss = (float(cfg["video_lambda"]) * v_loss +
                    float(cfg["frame_lambda"]) * f_loss +
                    fl * fc_loss + gl1 * gate_pen)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), float(cfg["grad_clip"]))
            opt.step()
            tot_loss += float(loss.detach()); tot_v += float(v_loss.detach())
            tot_f += float(f_loss.detach()); tot_fc += float(fc_loss.detach())
            nb += 1
        sched.step()

        gate_str = ""
        if hasattr(model, "aux_gate_logits") and model.aux_gate_logits is not None:
            gv = torch.sigmoid(model.aux_gate_logits).detach().cpu().numpy()
            gate_str = " gate:[" + ",".join(f"{v:.3f}" for v in gv) + "]"

        if msel == "fixed":
            # No test-set inspection during training; save final-epoch weights.
            best_path = os.path.join(run_dir, ckpt_name(cfg, 0.0, 0.0, epoch))
            torch.save({"model_state_dict": model.state_dict(), "cfg": cfg,
                        "auc": 0.0, "ap": 0.0, "epoch": epoch}, best_path)
            log_lines.append(f"[Epoch {epoch}/{n_epochs} | {time.time()-t0:.1f}s] "
                             f"loss:{tot_loss/max(nb,1):.4f} v:{tot_v/max(nb,1):.4f} "
                             f"f:{tot_f/max(nb,1):.4f} fc:{tot_fc/max(nb,1):.4f}"
                             + gate_str)
            log_lines.append(f"[Checkpoint] saved final-epoch {os.path.basename(best_path)}")
            best_epoch = epoch
            history.append({"epoch": epoch, "loss": tot_loss / max(nb, 1)})
        else:
            # Selection metric comes from internal val (msel='val') or test (legacy 'test').
            if msel == "val":
                auc, ap = evaluate_val(model, val_loader, device)
            else:
                auc, ap = evaluate(model, te_loader, cfg, device, int(cfg["smooth"]))
            metric = auc if cfg["best_metric"] == "auc" else ap
            improved = metric > best + float(cfg["early_stop_min_delta"])
            line = (f"[Epoch {epoch}/{cfg['epochs']} | {time.time()-t0:.1f}s] "
                    f"loss:{tot_loss/max(nb,1):.4f} v:{tot_v/max(nb,1):.4f} "
                    f"f:{tot_f/max(nb,1):.4f} fc:{tot_fc/max(nb,1):.4f} | "
                    f"{'val' if msel=='val' else 'test'} AUC:{auc:.4f} AP:{ap:.4f} | "
                    f"BEST {cfg['best_metric']}:{best:.4f}(e{best_epoch})" + gate_str)
            log_lines.append(line)
            history.append({"epoch": epoch, "auc": auc, "ap": ap, "metric": metric})
            if improved:
                best = metric
                best_auc, best_ap, best_epoch = auc, ap, epoch
                patience = 0
                if metric > float(cfg["save_threshold"]):
                    if best_path and os.path.exists(best_path):
                        try:
                            os.remove(best_path)
                        except OSError:
                            pass
                    best_path = os.path.join(run_dir, ckpt_name(cfg, auc, ap, epoch))
                    torch.save({"model_state_dict": model.state_dict(), "cfg": cfg,
                                "auc": auc, "ap": ap, "epoch": epoch}, best_path)
                    log_lines.append(f"[Checkpoint] saved {os.path.basename(best_path)}")
                else:
                    log_lines.append(f"[Checkpoint] metric {metric:.4f} below "
                                     f"{cfg['save_threshold']:.4f} -- not saved")
            else:
                patience += 1
                if patience >= int(cfg["early_stop_patience"]):
                    log_lines.append(f"[EarlyStop] no improvement for {patience} evals; "
                                     f"best {cfg['best_metric']}={best:.4f} at e{best_epoch}")
                    break

    # Final single test-set evaluation (never used for checkpoint selection).
    if msel in ("fixed", "val") and best_path is not None:
        sd = torch.load(best_path, map_location=device, weights_only=False)
        model.load_state_dict(sd["model_state_dict"])
        auc, ap = evaluate(model, te_loader, cfg, device, int(cfg["smooth"]))
        best_auc, best_ap = auc, ap
        best = auc if cfg["best_metric"] == "auc" else ap
        log_lines.append(f"[FinalTest] single evaluation of selected checkpoint: "
                         f"AUC={auc:.4f} AP={ap:.4f} (epoch {best_epoch})")
    if best_path is None:
        log_lines.append("[Checkpoint] No checkpoint saved -- metric never exceeded threshold")
    log_lines.append(f"[Best] {cfg['best_metric']}={best:.4f} AUC={best_auc:.4f} "
                     f"AP={best_ap:.4f} epoch={best_epoch} path={best_path}")
    log_lines.append("[Shutdown] local run complete -- no action taken")
    return {"cfg": cfg, "best": best, "best_auc": best_auc, "best_ap": best_ap,
            "best_epoch": best_epoch, "best_path": best_path, "history": history,
            "params": sum(p.numel() for p in model.parameters())}


def main():
    args = cfgmod.parser.parse_args()
    cfg = cfgmod.resolve(args)
    cfg["arch"] = "ldvn"
    cfg["teacher_input"] = True
    cfg["residual_calib"] = True
    cfg["n_teacher_channels"] = 4 if cfg.get("teacher_source") == "multi" else 1
    log_lines = []
    result = train_one(cfg, log_lines)
    out = os.path.join(cfg["out_dir"], cfg["dataset"])
    os.makedirs(out, exist_ok=True)
    stem = f"{cfg['dataset']}_ldvn_{cfg['tag']}"
    with open(os.path.join(out, stem + ".log"), "w", encoding="utf-8") as f:
        f.write("\n".join(log_lines) + "\n")
    with open(os.path.join(out, stem + ".json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1)
    print("\n".join(log_lines[-12:]))


if __name__ == "__main__":
    main()
