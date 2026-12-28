"""Standard-split data loaders for UCF-Crime / XD-Violence CLIP features.

No custom splits: video membership comes verbatim from the VadCLIP official
train/test CSV lists, and frame-level GT from the official VadCLIP .npy files.
Train videos aggregate all 10 clip views into one sequence; test videos use the
single clip specified by the official test CSV (the same clip the frozen VadCLIP
teacher scores were computed on).
"""

import os
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

_FEAT_CACHE = {}
_TEACHER_CACHE = {}


def _stem(path, dataset):
    b = os.path.basename(str(path)).rsplit(".", 1)[0]
    return b.rsplit("__", 1)[0]


def _is_anomalous(label, dataset):
    s = str(label)
    if dataset == "ucf":
        return s.strip().lower() != "normal"
    # XD: 'A' denotes normal; any B*/G* component is anomalous.
    return any(k in s for k in ("B1", "B2", "B4", "B5", "B6", "G"))


def _read_test_meta(cfg):
    key = (cfg["dataset"], cfg["list_root"])
    if key in _FEAT_CACHE:
        return _FEAT_CACHE[key]
    root = cfg["list_root"]
    csv = "ucf_CLIP_rgbtest.csv" if cfg["dataset"] == "ucf" else "xd_CLIP_rgbtest.csv"
    gtf = "gt_ucf.npy" if cfg["dataset"] == "ucf" else "gt.npy"
    df = pd.read_csv(os.path.join(root, csv))
    gt = np.load(os.path.join(root, gtf)).astype(np.float32)
    paths = [str(p) for p in df["path"]]
    lens = [np.load(p, mmap_mode="r").shape[0] for p in paths]
    assert sum(lens) * 16 == len(gt), (sum(lens) * 16, len(gt))
    meta = {"paths": paths, "labels": list(df["label"]), "lens": lens, "gt": gt}
    _FEAT_CACHE[key] = meta
    return meta


def _read_train_meta(cfg):
    key = ("train", cfg["dataset"], cfg["list_root"])
    if key in _FEAT_CACHE:
        return _FEAT_CACHE[key]
    csv = "ucf_CLIP_rgb.csv" if cfg["dataset"] == "ucf" else "xd_CLIP_rgb.csv"
    df = pd.read_csv(os.path.join(cfg["list_root"], csv))
    groups = defaultdict(list)
    for _, row in df.iterrows():
        groups[_stem(row["path"], cfg["dataset"])].append((str(row["path"]), row["label"]))
    items = []
    for stem, rows in sorted(groups.items()):
        paths = sorted((p for p, _ in rows), key=lambda p: int(os.path.basename(p).rsplit("__", 1)[1].split(".")[0]))
        lab = rows[0][1]
        items.append((stem, paths, _is_anomalous(lab, cfg["dataset"])))
    _FEAT_CACHE[key] = items
    return items


def _read_teacher_npz(path, key="scores"):
    z = np.load(path, allow_pickle=True)
    arr = z[key]
    return {str(s): np.asarray(a, dtype=np.float32) for s, a in zip(z["stems"], arr)}


def _teacher_specs(cfg, split):
    """Return list of (filename, npz_key) for the selected teacher source."""
    ds, src = cfg["dataset"], cfg.get("teacher_source", "dsanet")
    if split == "train":
        table = {
            "ucf": {
                "dsanet": [("ucf_train_dsanet_full.npz", "p1")],
                "reba": [("ucf_train_reba_full.npz", "p1")],
                "default": [("ucf_train_teacher_T4096_default_N800.npz", "scores")],
                "cbs15": [("ucf_train_teacher_T4096_cbs15_N800.npz", "scores")],
                "cbsms": [("ucf_train_teacher_T4096_default_N800.npz", "scores")],
                "ens": [("ucf_train_dsanet_full.npz", "p1"),
                        ("ucf_train_teacher_T4096_cbs15_N800.npz", "scores")],
                "multi": [("ucf_train_dsanet_full.npz", "p1"),
                          ("ucf_train_reba_full.npz", "p1"),
                          ("ucf_train_teacher_T4096_cbs15_N800.npz", "scores"),
                          ("ucf_train_teacher_T4096_default_N800.npz", "scores")],
            },
            "xd": {
                "dsanet": [("xd_train_dsanet_full.npz", "p1")],
                "reba": [("xd_train_reba_full.npz", "p1")],
                "default": [("xd_train_teacher_T4096_N800.npz", "scores")],
                "cbs15": [("xd_train_teacher_T4096_cbs15_N800.npz", "scores")],
                "cbsms": [("xd_train_teacher_T4096_cbsms_N800.npz", "scores")],
                "ens": [("xd_train_dsanet_full.npz", "p1"),
                        ("xd_train_teacher_T4096_cbs15_N800.npz", "scores"),
                        ("xd_train_teacher_T4096_cbsms_N800.npz", "scores")],
                "multi": [("xd_train_dsanet_full.npz", "p1"),
                          ("xd_train_reba_full.npz", "p1"),
                          ("xd_train_teacher_T4096_cbs15_N800.npz", "scores"),
                          ("xd_train_teacher_T4096_cbsms_N800.npz", "scores")],
            },
        }
    else:
        table = {
            "ucf": {
                "dsanet": [("ucf_test_dsanet_full.npz", "p1")],
                "reba": [("ucf_test_reba_full.npz", "p1")],
                "default": [("ucf_test_teacher_default_full.npz", "scores")],
                "cbs15": [("ucf_test_teacher_cbs15_full.npz", "scores")],
                "cbsms": [("ucf_test_teacher_cbs15_full.npz", "scores")],
                "ens": [("ucf_test_dsanet_full.npz", "p1"),
                        ("ucf_test_teacher_cbs15_full.npz", "scores")],
                "multi": [("ucf_test_dsanet_full.npz", "p1"),
                          ("ucf_test_reba_full.npz", "p1"),
                          ("ucf_test_teacher_cbs15_full.npz", "scores"),
                          ("ucf_test_teacher_default_full.npz", "scores")],
            },
            "xd": {
                "dsanet": [("xd_test_dsanet_full.npz", "p1")],
                "reba": [("xd_test_reba_full.npz", "p1")],
                "default": [("xd_test_teacher_cbs15_full.npz", "scores")],
                "cbs15": [("xd_test_teacher_cbs15_full.npz", "scores")],
                "cbsms": [("xd_test_teacher_cbsms_full.npz", "scores")],
                "ens": [("xd_test_dsanet_full.npz", "p1"),
                        ("xd_test_teacher_cbs15_full.npz", "scores"),
                        ("xd_test_teacher_cbsms_full.npz", "scores")],
                "multi": [("xd_test_dsanet_full.npz", "p1"),
                          ("xd_test_reba_full.npz", "p1"),
                          ("xd_test_teacher_cbs15_full.npz", "scores"),
                          ("xd_test_teacher_cbsms_full.npz", "scores")],
            },
        }
    return table[ds][src]


def _load_teacher(cfg, split):
    """Return {stem: 1-D scores} for single/ens, or {stem: (K,L) scores} for multi."""
    src = cfg.get("teacher_source", "dsanet")
    key = (f"teacher_{split}", cfg["dataset"], src)
    if key in _TEACHER_CACHE:
        return _TEACHER_CACHE[key]
    maps = [_read_teacher_npz(os.path.join(cfg["teacher_root"], fn), k)
            for fn, k in _teacher_specs(cfg, split)]
    if src == "multi":
        # Stack all teacher families as separate channels, first = dsanet (anchor).
        # Each channel is per-video min-max scaled to [0,1] so the LNN can fuse
        # families with different probability calibration; anchor keeps raw dsanet.
        out = {}
        stems = set().union(*[set(m.keys()) for m in maps])
        for s in stems:
            seqs = [m[s] for m in maps if s in m and len(m[s]) > 0]
            if not seqs:
                continue
            L = max(len(v) for v in seqs)
            chans = []
            for j, v in enumerate(seqs):
                if len(v) != L:
                    v = np.interp(np.linspace(0, len(v) - 1, L),
                                  np.arange(len(v)), v).astype(np.float32)
                if j > 0:
                    lo, hi = float(v.min()), float(v.max())
                    v = (v - lo) / max(hi - lo, 1e-6)
                chans.append(v)
            out[s] = np.stack(chans, axis=0).astype(np.float32)  # (K,L)
    elif len(maps) == 1:
        out = maps[0]
    else:
        # Per-video rank-normalized ensemble (scale-free across teacher families).
        from scipy.stats import rankdata
        out = {}
        stems = set().union(*[set(m.keys()) for m in maps])
        for s in stems:
            seqs = [m[s] for m in maps if s in m and len(m[s]) > 0]
            if not seqs:
                continue
            L = max(len(v) for v in seqs)
            parts = []
            for v in seqs:
                if len(v) != L:
                    v = np.interp(np.linspace(0, len(v) - 1, L),
                                  np.arange(len(v)), v).astype(np.float32)
                parts.append((rankdata(v) - 0.5) / len(v))
            out[s] = np.mean(parts, axis=0).astype(np.float32)
    _TEACHER_CACHE[key] = out
    return out


def _resample_teacher(t, n, is_multi):
    """Resample teacher to n steps. 1-D -> (n,), or (K,L) -> (n,K)."""
    if is_multi:
        K = t.shape[0]
        tt = np.linspace(0, t.shape[1] - 1, n)
        cols = [np.interp(tt, np.arange(t.shape[1]), t[k]) for k in range(K)]
        return np.stack(cols, axis=-1).astype(np.float32)  # (n,K)
    tt = np.linspace(0, len(t) - 1, n)
    return np.interp(tt, np.arange(len(t)), t).astype(np.float32)


def _load_teacher_train(cfg):
    return _load_teacher(cfg, "train")


def _load_teacher_test(cfg):
    return _load_teacher(cfg, "test")


def sample_uniform(L, T, rng):
    if L <= T:
        return np.arange(L)
    idx = np.linspace(0, L - 1, T)
    return np.clip(np.rint(idx), 0, L - 1).astype(np.int64)


def corrupt_feats(x, kind, level, rng):
    """x: (T, D) float32, normalized per segment. Test-time only by default."""
    if kind == "none" or level <= 0:
        return x
    y = x.copy()
    if kind == "gauss":
        y = y + rng.normal(0.0, level, size=y.shape).astype(np.float32)
    elif kind == "drop":
        T = y.shape[0]
        blk = 3
        n = max(1, int(level * T / blk))
        for _ in range(n):
            s = int(rng.integers(0, max(1, T - blk + 1)))
            y[s:s + blk] = 0.0
    elif kind == "scale":
        y = y * float(level)
    elif kind == "channel":
        D = y.shape[1]
        mask = rng.random(D) < float(level)
        y[:, mask] = 0.0
    return y.astype(np.float32)


class TrainDataset(Dataset):
    def __init__(self, cfg):
        self.cfg = cfg
        self.items = _read_train_meta(cfg)
        self.teacher = _load_teacher_train(cfg)
        self.is_multi = cfg.get("teacher_source", "dsanet") == "multi"
        self.teacher_channels = (cfg.get("n_teacher_channels", 4) if self.is_multi else 1)
        self.T = int(cfg["T"])
        self.rng = np.random.default_rng(int(cfg["seed"]))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        stem, paths, anomalous = self.items[i]
        arrs = [np.load(p).astype(np.float32) for p in paths]
        L = min(a.shape[0] for a in arrs)
        mode = self.cfg.get("train_view_mode", "avg")
        if mode == "avg":
            feat = np.stack([a[:L] for a in arrs], axis=0).mean(axis=0)  # (L, 512)
        elif mode == "single":
            feat = arrs[0][:L]
        elif mode == "random":
            # Random view each access so the model sees all views over epochs;
            # each view is a single clip, matching the test-time distribution.
            vi = int(self.rng.integers(0, len(arrs)))
            feat = arrs[vi][:L]
        else:
            feat = np.stack([a[:L] for a in arrs], axis=0).mean(axis=0)
        # L2-normalize per segment (feature magnitude is uninformative / RTFM)
        feat = feat / np.maximum(np.linalg.norm(feat, axis=1, keepdims=True), 1e-6)
        idx = sample_uniform(feat.shape[0], self.T, self.rng)
        n_valid = len(idx)
        x = feat[idx].astype(np.float32)

        t = self.teacher.get(stem)
        K = self.teacher_channels
        if t is not None:
            teacher = _resample_teacher(t, len(idx), self.is_multi)
            valid = 1.0
        elif not anomalous:
            teacher = (np.zeros((len(idx), K), dtype=np.float32) if self.is_multi
                       else np.zeros(len(idx), dtype=np.float32))
            valid = 1.0
        else:
            teacher = (np.full((len(idx), K), 0.5, dtype=np.float32) if self.is_multi
                       else np.full(len(idx), 0.5, dtype=np.float32))
            valid = 0.0

        if self.cfg.get("corrupt_train", "none") != "none":
            x = corrupt_feats(x, self.cfg["corrupt_train"],
                              float(self.cfg.get("corruption_level", 0.2)), self.rng)
        # Teacher-noise augmentation: corrupt the INPUT teacher probability but
        # keep the clean teacher as the frame-level distillation target. This
        # trains the temporal head to denoise a jittery evidence stream.
        teacher_input = teacher.copy()
        tn = float(self.cfg.get("teacher_noise_train", 0.0))
        if tn > 0:
            teacher_input = np.clip(teacher_input + self.rng.normal(0, tn, size=teacher_input.shape),
                                    1e-4, 1 - 1e-4).astype(np.float32)

        # Pad short videos to T with the last observation; mask marks real steps.
        if n_valid < self.T:
            pad = self.T - n_valid
            x = np.concatenate([x, np.repeat(x[-1:], pad, axis=0)], axis=0)
            teacher = np.concatenate([teacher, np.repeat(teacher[-1:], pad, axis=0)], axis=0)
            teacher_input = np.concatenate([teacher_input, np.repeat(teacher_input[-1:], pad, axis=0)], axis=0)
        mask = np.zeros(self.T, dtype=np.float32)
        mask[:n_valid] = 1.0

        return (torch.from_numpy(x.astype(np.float32)), torch.from_numpy(teacher.astype(np.float32)),
                torch.from_numpy(teacher_input.astype(np.float32)),
                torch.tensor(float(anomalous), dtype=torch.float32),
                torch.tensor(valid, dtype=torch.float32),
                torch.from_numpy(mask), stem)


def train_collate(batch):
    return (torch.stack([b[0] for b in batch]),   # x
            torch.stack([b[1] for b in batch]),   # teacher clean target
            torch.stack([b[2] for b in batch]),   # teacher input (possibly noisy)
            torch.stack([b[3] for b in batch]),   # y
            torch.stack([b[4] for b in batch]),   # valid
            torch.stack([b[5] for b in batch]),   # mask
            [b[6] for b in batch])


class TestDataset(Dataset):
    """One official test clip per video; full temporal resolution."""
    def __init__(self, cfg, corruption="none", level=0.0, seed=0, teacher_noise=0.0):
        self.cfg = cfg
        self.meta = _read_test_meta(cfg)
        self.teacher = _load_teacher_test(cfg)
        self.is_multi = cfg.get("teacher_source", "dsanet") == "multi"
        self.teacher_channels = (cfg.get("n_teacher_channels", 4) if self.is_multi else 1)
        self.corruption = corruption
        self.level = level
        self.teacher_noise = float(teacher_noise)
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.meta["paths"])

    def __getitem__(self, i):
        p = self.meta["paths"][i]
        x = np.load(p).astype(np.float32)
        x = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-6)
        x = corrupt_feats(x, self.corruption, self.level, self.rng)
        stem = _stem(p, self.cfg["dataset"])
        t = self.teacher.get(stem)
        if t is None:
            t = (np.zeros((self.teacher_channels, len(x)), dtype=np.float32) if self.is_multi
                 else np.zeros(len(x), dtype=np.float32))
        elif self.is_multi:
            t = np.asarray(t, dtype=np.float32)[:, :len(x)]
            if t.shape[1] < len(x):
                t = np.pad(t, ((0, 0), (0, len(x) - t.shape[1])), mode="edge")
        else:
            t = np.asarray(t, dtype=np.float32)[:len(x)]
            if len(t) < len(x):
                t = np.pad(t, (0, len(x) - len(t)), mode="edge")
        t_input = t.copy()
        if self.teacher_noise > 0:
            t_input = np.clip(t_input + self.teacher_noise * self.rng.normal(size=t_input.shape),
                              1e-4, 1 - 1e-4).astype(np.float32)
        if self.is_multi:
            t_input = t_input.T  # (K,L) -> (L,K) to match x (L,512)
        return torch.from_numpy(x), torch.from_numpy(t_input), stem


def test_collate(batch):
    return ([b[0] for b in batch], [b[1] for b in batch], [b[2] for b in batch])


class ValDataset(Dataset):
    """Internal validation split carved from official training videos.

    Uses single-view features (matching test-time distribution) and the frozen
    teacher stream; labels are video-level broadcast to segments because official
    training videos have no frame-level annotations. Used only for model selection
    (best epoch / early stopping) so the official test set is never inspected
    during training.
    """
    def __init__(self, cfg, items):
        self.cfg = cfg
        self.items = items
        self.teacher = _load_teacher_train(cfg)
        self.is_multi = cfg.get("teacher_source", "dsanet") == "multi"
        self.teacher_channels = (cfg.get("n_teacher_channels", 4) if self.is_multi else 1)
        self.T = int(cfg["T"])

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        stem, paths, anomalous = self.items[i]
        arrs = [np.load(p).astype(np.float32) for p in paths]
        L = min(a.shape[0] for a in arrs)
        feat = arrs[0][:L]
        feat = feat / np.maximum(np.linalg.norm(feat, axis=1, keepdims=True), 1e-6)
        idx = sample_uniform(feat.shape[0], self.T, np.random.default_rng(0))
        x = feat[idx].astype(np.float32)
        t = self.teacher.get(stem)
        K = self.teacher_channels
        if t is not None:
            teacher = _resample_teacher(t, len(idx), self.is_multi)
        elif not anomalous:
            teacher = (np.zeros((len(idx), K), dtype=np.float32) if self.is_multi
                       else np.zeros(len(idx), dtype=np.float32))
        else:
            teacher = (np.full((len(idx), K), 0.5, dtype=np.float32) if self.is_multi
                       else np.full(len(idx), 0.5, dtype=np.float32))
        if len(idx) < self.T:
            pad = self.T - len(idx)
            x = np.concatenate([x, np.repeat(x[-1:], pad, axis=0)], axis=0)
            teacher = np.concatenate([teacher, np.repeat(teacher[-1:], pad, axis=0)], axis=0)
        mask = np.zeros(self.T, dtype=np.float32)
        mask[:len(idx)] = 1.0
        return (torch.from_numpy(x.astype(np.float32)),
                torch.from_numpy(teacher.astype(np.float32)),
                torch.tensor(float(anomalous), dtype=torch.float32),
                torch.from_numpy(mask), stem)


def val_collate(batch):
    return (torch.stack([b[0] for b in batch]),   # x
            torch.stack([b[1] for b in batch]),   # teacher
            torch.stack([b[2] for b in batch]),   # video label
            torch.stack([b[3] for b in batch]),   # mask
            [b[4] for b in batch])


def make_loaders(cfg, split_val=False):
    """Return (tr, te) or (tr, val, te) when split_val=True.

    split_val carves a deterministic internal validation split out of the official
    training videos (never touching the official test set) for leakage-free model
    selection.
    """
    tr = TrainDataset(cfg)
    te = TestDataset(cfg, corruption=cfg.get("corruption", "none"),
                     level=float(cfg.get("corruption_level", 0.0)),
                     seed=int(cfg["seed"]) + 1000,
                     teacher_noise=float(cfg.get("teacher_noise_test", 0.0)))
    if not split_val:
        return tr, te
    ratio = float(cfg.get("val_ratio", 0.15))
    rng = np.random.default_rng(int(cfg["seed"]) + 777)
    idx_all = np.arange(len(tr.items))
    rng.shuffle(idx_all)
    n_val = max(1, int(round(ratio * len(tr.items))))
    val_idx = set(idx_all[:n_val].tolist())
    tr.items = [it for i, it in enumerate(tr.items) if i not in val_idx]
    val_items = [it for i, it in enumerate(TrainDataset(cfg).items) if i in val_idx]
    val = ValDataset(cfg, val_items)
    return tr, val, te
