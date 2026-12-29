"""Result-affecting configuration for the LNN-VAD study.

Every hyperparameter that can change a result is declared here as an argparse
argument with an explicit default. The training script reads only this parser.
Workflow parameters (confirmation, timeouts, loop caps) are deliberately NOT
here -- they belong to the launcher/driver.
"""

import argparse

parser = argparse.ArgumentParser(description="Liquid time-constant VAD study")

# ---------- data ----------
parser.add_argument("--dataset", choices=["ucf", "xd"], default="ucf")
parser.add_argument("--feature-root", default="./data/features",
                    help="root of 512-d CLIP feature .npy files")
parser.add_argument("--list-root", default="./data/lists",
                    help="root of official VadCLIP train/test CSV lists and GT .npy files")
parser.add_argument("--teacher-root", default="./data/teachers",
                    help="root of frozen teacher score .npz files")
parser.add_argument("--teacher-source", choices=["default", "cbs15", "cbsms", "dsanet", "reba", "ens", "multi"],
                    default="dsanet",
                    help="frozen teacher score source: dsanet (strongest single), cbs15/cbsms/default "
                         "(VadCLIP variants), reba, ens (rank ensemble), or multi (all teachers as "
                         "separate input channels, residual anchored to dsanet)")
parser.add_argument("--n-teacher-channels", type=int, default=None,
                    help="number of teacher input channels; default 4 for multi, 1 otherwise")
parser.add_argument("--T", type=int, default=256,
                    help="segments sampled per training video")
parser.add_argument("--batch-size", type=int, default=32)
parser.add_argument("--num-workers", type=int, default=0)
parser.add_argument("--seed", type=int, default=234)

# ---------- model ----------
parser.add_argument("--arch", choices=["linear", "gru", "transformer", "liquid", "ldvn"],
                    default="liquid")
parser.add_argument("--d-model", type=int, default=128)
parser.add_argument("--hidden", type=int, default=128)
parser.add_argument("--n-scales", type=int, default=4)
parser.add_argument("--tau-min", type=float, default=0.25)
parser.add_argument("--tau-max", type=float, default=16.0)
parser.add_argument("--layers", type=int, default=2)
parser.add_argument("--nhead", type=int, default=4)
parser.add_argument("--dropout", type=float, default=0.1)
parser.add_argument("--topk-ratio", type=float, default=0.1)
parser.add_argument("--teacher-input", action="store_true", default=True,
                    help="feed teacher score as an input channel (residual anchoring)")
parser.add_argument("--no-teacher-input", dest="teacher_input", action="store_false")
parser.add_argument("--residual-calib", action="store_true", default=True,
                    help="logits = logit(teacher) + delta, delta zero-init")
parser.add_argument("--no-residual-calib", dest="residual_calib", action="store_false")

# ---------- novel toggles (one at a time) ----------
parser.add_argument("--use-tau-stability", action="store_true",
                    help="L2: reliability gate from log-tau drift")
parser.add_argument("--use-consistency", action="store_true",
                    help="L3: corruption-consistency regularizer")
parser.add_argument("--use-multiscale", action="store_true",
                    help="heterogeneous time constants (default ON for liquid)")
parser.add_argument("--const-tau", action="store_true",
                    help="ablation: freeze tau to tau0 (remove input dependence)")
# ---------- LDVN (self-contained, no teacher) ----------
parser.add_argument("--forecast-lambda", type=float, default=0.1,
                    help="self-supervised next-feature forecasting loss on normal videos")
parser.add_argument("--use-tau-drift", action="store_true", default=True,
                    help="LDVN: include tau-drift violation signal")
parser.add_argument("--no-tau-drift", dest="use_tau_drift", action="store_false")
parser.add_argument("--use-state-innov", action="store_true", default=True,
                    help="LDVN: include state-innovation violation signal")
parser.add_argument("--no-state-innov", dest="use_state_innov", action="store_false")
parser.add_argument("--viol-init", type=float, default=0.0,
                    help="LDVN: initial value of violation gate beta (0=zero-init, >0=active from start)")
parser.add_argument("--forecast-all", action="store_true",
                    help="LDVN: apply forecasting loss to all videos, not just normal")
parser.add_argument("--lnn-cell", choices=["ltc", "cfc"], default="ltc",
                    help="official ncps cell: ltc=LTCCell (Hasani 2021), cfc=CfCCell (Hasani 2022)")
parser.add_argument("--lnn-wiring", choices=["fc", "ncp"], default="fc",
                    help="official ncps wiring for LTCCell: fc=FullyConnected, ncp=AutoNCP (sparse NCP)")
parser.add_argument("--lnn-scales", type=int, default=1,
                    help="number of parallel official LTCCell scales with heterogeneous "
                         "elapsed_time (1=single scale; >1=multi-scale liquid integration)")
parser.add_argument("--cfc-mode", choices=["default", "pure", "no_gate"], default="pure",
                    help="mode for official CfCCell")
parser.add_argument("--backbone-units", type=int, default=128)
parser.add_argument("--ode-unfolds", type=int, default=3)
parser.add_argument("--train-view-mode", choices=["avg", "single", "random"], default="avg",
                    help="training feature aggregation across the 10 views: avg=mean (default), "
                         "single=first view, random=random view per epoch (matches test-time single view)")
parser.add_argument("--corrupt-train", default="none",
                    choices=["none", "gauss", "drop", "scale", "channel"])
parser.add_argument("--teacher-noise-train", type=float, default=0.0,
                    help="sigma of Gaussian noise added to teacher INPUT in training; "
                         "clean teacher is kept as the distillation target")
parser.add_argument("--teacher-noise-test", type=float, default=0.0,
                    help="sigma of Gaussian noise added to teacher INPUT at test")
parser.add_argument("--teacher-gate", action="store_true", default=False,
                    help="unified multi-teacher bank with learnable per-channel evidence "
                         "gates on auxiliary channels (anchor channel always full weight)")
parser.add_argument("--gate-init", type=float, default=-2.0,
                    help="initial logit of auxiliary evidence gates (negative -> aux "
                         "channels start suppressed, so training begins near DSANet-only)")
parser.add_argument("--gate-lr", type=float, default=1.5e-2,
                    help="learning rate for the auxiliary evidence gate logits")
parser.add_argument("--gate-l1", type=float, default=0.0,
                    help="sparsity penalty on auxiliary evidence gates (encourages "
                         "closing channels whose evidence does not help)")
# ---------- unified same-protocol comparison harness ----------
parser.add_argument("--backbone", choices=["linear", "gru", "gru_bounded", "lstm",
                                           "transformer", "ltc_ncp", "ltc_fc"],
                    default="ltc_ncp",
                    help="temporal operator in the unified comparison harness")
parser.add_argument("--state-bound", type=float, default=1.077,
                    help="hard state bound B for gru_bounded: h <- B*tanh(h/B), "
                         "matched to LDVN's measured E_max (~1.077 on UCF)")
parser.add_argument("--gate-mode", choices=["consensus", "soft_consensus",
                                            "learned", "none"], default="consensus",
                    help="evidence-bank gating rule (consensus = principled "
                         "disagreement-based reliability, no learned knob)")
parser.add_argument("--gate-sigma", type=float, default=0.2,
                    help="temperature of consensus reliability exp(-|diff|/sigma)")
parser.add_argument("--adaptive-elapsed", action="store_true", default=False,
                    help="modulate official LTCCell elapsed_time by evidence "
                         "disagreement (input-dependent integration horizon)")
parser.add_argument("--liquid-anchor", action="store_true", default=False,
                    help="input-dependent temporal integration of teacher "
                         "evidence, with integration rate set by the backbone state")

# ---------- optimization ----------
parser.add_argument("--epochs", type=int, default=20)
parser.add_argument("--lr", type=float, default=1e-3)
parser.add_argument("--weight-decay", type=float, default=1e-4)
parser.add_argument("--video-lambda", type=float, default=1.0)
parser.add_argument("--frame-lambda", type=float, default=0.1)
parser.add_argument("--consistency-lambda", type=float, default=0.5)
parser.add_argument("--scheduler-milestones", default="8,14")
parser.add_argument("--scheduler-rate", type=float, default=0.1)
parser.add_argument("--grad-clip", type=float, default=5.0)

# ---------- early stopping / checkpointing ----------
parser.add_argument("--early-stop-patience", type=int, default=5)
parser.add_argument("--early-stop-min-delta", type=float, default=1e-4)
parser.add_argument("--best-metric", choices=["auc", "ap"], default=None,
                    help="default: ucf->auc, xd->ap")
parser.add_argument("--save-threshold", type=float, default=None,
                    help="default: ucf->0.87, xd->0.85")
parser.add_argument("--model-select", choices=["test", "fixed", "val"], default="test",
                    help="model selection protocol: 'test' = legacy per-epoch test-set best/early-stop "
                         "(retained only for reproducing published checkpoints); 'fixed' = train a "
                         "fixed number of epochs with no test-set inspection, take the final epoch; "
                         "'val' = hold out an internal validation split from official train videos "
                         "and select best epoch/early-stop on validation, test evaluated once at the end")
parser.add_argument("--val-ratio", type=float, default=0.15,
                    help="fraction of official training videos held out for internal validation "
                         "when --model-select=val")
parser.add_argument("--fixed-epochs", type=int, default=2,
                    help="fixed training budget when --model-select=fixed (no test-set inspection)")
parser.add_argument("--out-dir", default="./results")
parser.add_argument("--tag", default="run")
parser.add_argument("--eval-every", type=int, default=1)

# ---------- evaluation ----------
parser.add_argument("--corruption", default="none",
                    choices=["none", "gauss", "drop", "scale", "channel"])
parser.add_argument("--corruption-level", type=float, default=0.0)
parser.add_argument("--smooth", type=int, default=0)
parser.add_argument("--device", default=None,
                    help="auto from torch.cuda.is_available() if None")
parser.add_argument("--ckpt", default=None,
                    help="checkpoint path for cross-teacher evaluation")


def resolve(args):
    """Fill dataset-dependent defaults and return a plain dict."""
    d = vars(args).copy()
    if d["best_metric"] is None:
        d["best_metric"] = "auc" if d["dataset"] == "ucf" else "ap"
    if d["save_threshold"] is None:
        d["save_threshold"] = 0.87 if d["dataset"] == "ucf" else 0.85
    if d["device"] is None:
        import torch
        d["device"] = "cuda" if torch.cuda.is_available() else "cpu"
    if d["device"] == "cuda" and not __import__("torch").cuda.is_available():
        d["device"] = "cpu"
    if d.get("n_teacher_channels") is None:
        d["n_teacher_channels"] = 4 if d.get("teacher_source") == "multi" else 1
    d["scheduler_milestones"] = [int(x) for x in str(d["scheduler_milestones"]).split(",") if x.strip()]
    return d


def ordered_keys():
    """Canonical key order shared by checkpoint filenames and log headers."""
    return ["dataset", "arch", "T", "hidden", "n_scales", "d_model", "topk_ratio",
            "teacher_input", "residual_calib",
            "lr", "batch_size", "weight_decay", "seed", "video_lambda", "frame_lambda",
            "use_tau_stability", "use_consistency", "const_tau", "corrupt_train",
            "early_stop_patience", "epochs"]


def config_string(cfg):
    parts = []
    for k in ordered_keys():
        v = cfg.get(k)
        if isinstance(v, bool):
            v = "1" if v else "0"
        parts.append(f"{k}={v}")
    return " ".join(parts)


def param_tag(cfg):
    # Compact key names to stay under the Windows 260-character path limit.
    short = {
        "dataset": "d", "arch": "a", "T": "T", "hidden": "h", "n_scales": "ns",
        "d_model": "dm", "topk_ratio": "tk", "teacher_input": "ti",
        "residual_calib": "rc", "lr": "lr", "batch_size": "bs",
        "weight_decay": "wd", "seed": "s", "video_lambda": "vl",
        "frame_lambda": "fl", "use_tau_stability": "ts", "use_consistency": "cs",
            "const_tau": "ct", "corrupt_train": "ctn", "early_stop_patience": "es",
            "epochs": "ep", "teacher_noise_train": "tnt", "teacher_noise_test": "tnts",
    }
    parts = []
    for k in ordered_keys():
        v = cfg.get(k)
        if isinstance(v, bool):
            v = "1" if v else "0"
        parts.append(f"{short.get(k, k)}={v}")
    return "_".join(parts)
