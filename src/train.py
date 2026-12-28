"""Training and evaluation entry point.

Run command (single line, all key defaults resolved):
  python -u src/train.py --dataset ucf --arch liquid --use-tau-stability ...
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
from data import make_loaders, test_collate, train_collate
from models import MILModel


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_run_dir(cfg):
    out = os.path.join(cfg["out_dir"], cfg["dataset"])
    os.makedirs(out, exist_ok=True)
    return out


def ckpt_name(cfg, auc, ap, epoch):
    return (f"{cfg['dataset'].upper()}_auc{auc:.4f}_ap{ap:.4f}_e{epoch}_"
            f"{cfgmod.param_tag(cfg)}.pth")


def evaluate(model, loader, cfg, device, smooth=0):
    model.eval()
    scores, teacher = [], []
    with torch.no_grad():
        for xs, ts, _ in loader:
            outs = []
            for x, t in zip(xs, ts):
                x = x.unsqueeze(0).to(device, non_blocking=True)
                t = t.unsqueeze(0).to(device, non_blocking=True)
                bag, diag = model(x, teacher=t)
                s = torch.sigmoid(diag["logits"])[0].cpu().numpy()
                if smooth and smooth > 1:
                    k = np.ones(smooth, dtype=np.float32) / smooth
                    s = np.convolve(s, k, mode="same")
                outs.append(s.astype(np.float32))
            scores.append(np.concatenate(outs))
            teacher.append(np.concatenate([t.numpy() for t in ts]))
    flat = np.repeat(np.concatenate(scores), 16)
    gt = loader.dataset.meta["gt"]
    n = min(len(flat), len(gt))
    flat, gt = flat[:n], gt[:n]
    auc = float(roc_auc_score(gt, flat))
    ap = float(average_precision_score(gt, flat))
    return auc, ap, flat, gt


def train_one(cfg, log_lines, confirm_note="human-confirmed"):
    set_seed(int(cfg["seed"]))
    device = torch.device(cfg["device"])
    run_dir = make_run_dir(cfg)
    tr, te = make_loaders(cfg)
    tr_loader = DataLoader(tr, batch_size=int(cfg["batch_size"]), shuffle=True,
                           num_workers=int(cfg["num_workers"]), collate_fn=train_collate,
                           pin_memory=(device.type == "cuda"))
    te_loader = DataLoader(te, batch_size=1, shuffle=False,
                           num_workers=0, collate_fn=test_collate)

    model = MILModel(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=float(cfg["lr"]),
                            weight_decay=float(cfg["weight_decay"]))
    sched = torch.optim.lr_scheduler.MultiStepLR(opt, milestones=cfg["scheduler_milestones"],
                                                 gamma=float(cfg["scheduler_rate"]))

    # ---- log header (mandatory order) ----
    cmd = "python -u src/train.py " + " ".join(
        f"--{k}={v}" for k, v in cfg.items() if k in cfgmod.ordered_keys())
    log_lines.append(f"[RunCommand] {cmd}")
    log_lines.append(f"[Launch] {confirm_note}")
    log_lines.append(f"[Config] {cfgmod.config_string(cfg)}")
    log_lines.append(f"[Threshold] dataset={cfg['dataset']} metric={cfg['best_metric']} "
                     f"threshold={cfg['save_threshold']:.4f}")
    log_lines.append(f"[Params] total={sum(p.numel() for p in model.parameters())}")

    best = -1.0
    best_auc = best_ap = 0.0
    best_epoch = -1
    best_path = None
    patience = 0
    history = []

    for epoch in range(1, int(cfg["epochs"]) + 1):
        t0 = time.time()
        model.train()
        tot_loss = tot_v = tot_f = tot_c = 0.0
        nb = 0
        for x, teacher, teacher_in, y, valid, mask, _ in tr_loader:
            x = x.to(device, non_blocking=True)
            teacher = teacher.to(device, non_blocking=True)         # clean target
            teacher_in = teacher_in.to(device, non_blocking=True)   # noisy input
            y = y.to(device, non_blocking=True)
            valid = valid.to(device, non_blocking=True)
            mask = mask.to(device, non_blocking=True)
            bag, diag = model(x, teacher=teacher_in)
            logits = diag["logits"]

            w = valid[:, None] * mask
            v_loss = F.binary_cross_entropy_with_logits(bag, y)
            fmap = F.binary_cross_entropy_with_logits(logits, teacher, reduction="none")
            f_loss = (fmap * w).sum() / w.sum().clamp(min=1.0)

            c_loss = torch.zeros((), device=device)
            if cfg.get("use_consistency", False):
                g = torch.Generator(device="cpu").manual_seed(int(cfg["seed"]) + epoch)
                noise = torch.randn(x.shape, generator=g).to(device) * 0.2
                _, diag2 = model(x + noise, teacher=teacher_in)
                c_loss = F.mse_loss(torch.sigmoid(logits), torch.sigmoid(diag2["logits"]))
                c_loss = c_loss.float()

            loss = (float(cfg["video_lambda"]) * v_loss +
                    float(cfg["frame_lambda"]) * f_loss +
                    float(cfg["consistency_lambda"]) * c_loss)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), float(cfg["grad_clip"]))
            opt.step()
            tot_loss += float(loss.detach()); tot_v += float(v_loss.detach())
            tot_f += float(f_loss.detach()); tot_c += float(c_loss.detach()); nb += 1
        sched.step()

        if epoch % int(cfg["eval_every"]) == 0:
            auc, ap, _, _ = evaluate(model, te_loader, cfg, device, int(cfg["smooth"]))
            metric = auc if cfg["best_metric"] == "auc" else ap
            improved = metric > best + float(cfg["early_stop_min_delta"])
            line = (f"[Epoch {epoch}/{cfg['epochs']} | {time.time()-t0:.1f}s] "
                    f"loss:{tot_loss/max(nb,1):.4f} v:{tot_v/max(nb,1):.4f} "
                    f"f:{tot_f/max(nb,1):.4f} c:{tot_c/max(nb,1):.4f} | "
                    f"AUC:{auc:.4f} AP:{ap:.4f} | BEST {cfg['best_metric']}:{best:.4f}(e{best_epoch})")
            log_lines.append(line)
            history.append({"epoch": epoch, "auc": auc, "ap": ap, "metric": metric})
            if improved:
                best = metric
                best_auc, best_ap, best_epoch = auc, ap, epoch
                patience = 0
                if metric > float(cfg["save_threshold"]):
                    # delete previous best (never keep >1 best per run)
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
                    log_lines.append(f"[Checkpoint] metric {metric:.4f} below threshold "
                                     f"{cfg['save_threshold']:.4f} -- not saved")
            else:
                patience += 1
                if patience >= int(cfg["early_stop_patience"]):
                    log_lines.append(f"[EarlyStop] no improvement for {patience} evals; "
                                     f"best {cfg['best_metric']}={best:.4f} at e{best_epoch}")
                    break

    if best_path is None:
        log_lines.append(f"[Checkpoint] No checkpoint saved -- metric never exceeded "
                         f"threshold {cfg['save_threshold']:.4f}")
    log_lines.append(f"[Best] {cfg['best_metric']}={best:.4f} AUC={best_auc:.4f} "
                     f"AP={best_ap:.4f} epoch={best_epoch} path={best_path}")
    log_lines.append("[Shutdown] local run complete -- no action taken")

    result = {"cfg": cfg, "best": best, "best_auc": best_auc, "best_ap": best_ap,
              "best_epoch": best_epoch, "best_path": best_path, "history": history,
              "params": sum(p.numel() for p in model.parameters())}
    return result


def main():
    args = cfgmod.parser.parse_args()
    cfg = cfgmod.resolve(args)
    log_lines = []
    result = train_one(cfg, log_lines, confirm_note="plan-confirmed (iteration 1)")
    out = os.path.join(cfg["out_dir"], cfg["dataset"])
    os.makedirs(out, exist_ok=True)
    stem = f"{cfg['dataset']}_{cfg['arch']}_{cfg['tag']}"
    with open(os.path.join(out, stem + ".log"), "w", encoding="utf-8") as f:
        f.write("\n".join(log_lines) + "\n")
    with open(os.path.join(out, stem + ".json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1)
    print("\n".join(log_lines[-12:]))


if __name__ == "__main__":
    main()
