"""Temporal heads for weakly-supervised VAD.

Linear / GRU / Transformer are matched-capacity baselines. LiquidHead is the
closed-form continuous-time model with input-dependent time constants.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class FeatureProj(nn.Module):
    def __init__(self, d_in=512, d_out=128, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, d_out), nn.GELU(), nn.LayerNorm(d_out),
            nn.Dropout(dropout))

    def forward(self, x):
        return self.net(x)


class FrameScorer(nn.Module):
    """Shared projection + temporal head -> per-segment logits.

    Returns dict with 'logits' (B,T) and optional 'tau', 'rho' for diagnostics.
    """
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        arch = cfg["arch"]
        d = int(cfg["d_model"])
        self.use_teacher = bool(cfg.get("teacher_input", True))
        in_dim = 513 if self.use_teacher else 512
        self.proj = FeatureProj(in_dim, d, cfg["dropout"])

        if arch == "linear":
            self.head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Dropout(cfg["dropout"]),
                                      nn.Linear(d, 1))
        elif arch == "gru":
            self.rnn = nn.GRU(d, max(8, d // 2), batch_first=True, bidirectional=True)
            self.head = nn.Linear(d, 1)
        elif arch == "transformer":
            layer = nn.TransformerEncoderLayer(
                d_model=d, nhead=int(cfg["nhead"]), dim_feedforward=2 * d,
                dropout=cfg["dropout"], activation="gelu", batch_first=True,
                norm_first=True)
            self.enc = nn.TransformerEncoder(layer, num_layers=int(cfg["layers"]))
            self.norm = nn.LayerNorm(d)
            self.head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
        elif arch == "liquid":
            self.S = int(cfg["n_scales"]) if cfg.get("use_multiscale", True) else 1
            H = int(cfg["hidden"])
            assert H % self.S == 0
            self.G = H // self.S
            self.W = nn.Parameter(torch.empty(self.S, d, self.G))
            self.U = nn.Parameter(torch.empty(self.S, self.G, self.G))
            self.b = nn.Parameter(torch.zeros(self.S, self.G))
            self.tau_net = nn.Linear(d, self.S)
            tau_init = (np.array([float(cfg["tau_min"])]) if self.S == 1 else
                        np.geomspace(cfg["tau_min"], cfg["tau_max"], self.S))
            self.tau0 = nn.Parameter(torch.tensor(tau_init, dtype=torch.float32))
            self.head = nn.Linear(H, 1)
            for s in range(self.S):
                nn.init.xavier_uniform_(self.W[s])
                nn.init.orthogonal_(self.U[s], gain=0.5)
            nn.init.zeros_(self.tau_net.weight)
            nn.init.zeros_(self.tau_net.bias)
        else:
            raise ValueError(arch)

        # Residual calibration: zero-init the final output layer so the model
        # starts exactly at the frozen teacher logit and learns only a delta.
        if cfg.get("residual_calib", True) and cfg.get("teacher_input", True):
            if arch == "linear":
                out_layer = self.head[-1]
            elif arch == "transformer":
                out_layer = self.head[-1]
            elif arch == "liquid":
                out_layer = self.head
            else:
                out_layer = None
            if out_layer is not None:
                nn.init.zeros_(out_layer.weight)
                nn.init.zeros_(out_layer.bias)

        # L2: tau-stability reliability gate (liquid only)
        self.use_tau_stability = bool(cfg.get("use_tau_stability", False)) and arch == "liquid"
        if self.use_tau_stability:
            self.log_mu = nn.Parameter(torch.zeros(()))
            self.log_sigma = nn.Parameter(torch.tensor(-2.0))
            self.beta = nn.Parameter(torch.zeros(()))  # zero-init -> no effect at start

    def forward(self, x, teacher=None, return_diag=False):
        # x: (B,T,512); teacher: (B,T) probability from the frozen VadCLIP.
        use_teacher = self.use_teacher and teacher is not None
        if use_teacher:
            x = torch.cat([x, teacher.unsqueeze(-1)], dim=-1)
        z = self.proj(x)                       # (B,T,D)
        B, T, D = z.shape
        diag = {}
        if self.cfg["arch"] == "liquid":
            inp = torch.einsum("btd,sdg->btsg", z, self.W)
            if self.cfg.get("const_tau", False):
                tau = F.softplus(self.tau0).view(1, 1, self.S).expand(B, T, self.S)
            else:
                tau = F.softplus(self.tau0 + self.tau_net(z))  # (B,T,S)
            alpha = torch.exp(-1.0 / tau)                      # (B,T,S)
            h = z.new_zeros(B, self.S, self.G)
            out = []
            rho_all = []
            for t in range(T):
                rec = torch.einsum("bsg,sgh->bsh", h, self.U)
                cand = torch.tanh(inp[:, t] + rec + self.b)
                a = alpha[:, t].unsqueeze(-1)
                h = a * h + (1 - a) * cand
                out.append(self.head(h.reshape(B, -1)).squeeze(-1))
                if self.use_tau_stability:
                    if t == 0:
                        rho_all.append(torch.zeros(B, self.S, device=z.device))
                    else:
                        rho_all.append((torch.log(tau[:, t]) - torch.log(tau[:, t - 1])).abs())
            logits = torch.stack(out, dim=1)
            if self.use_tau_stability:
                rho = torch.stack(rho_all, dim=1).mean(dim=-1)   # (B,T)
                sigma = F.softplus(self.log_sigma) + 1e-4
                r = torch.sigmoid(-(rho - self.log_mu) / sigma)
                logits = logits * (1.0 + self.beta * r)
                diag["rho"] = rho
                diag["tau"] = tau
            if return_diag:
                diag["tau"] = tau
        else:
            if self.cfg["arch"] == "linear":
                h = z
            elif self.cfg["arch"] == "gru":
                h, _ = self.rnn(z)
            else:
                h = self.norm(self.enc(z))
            logits = self.head(h).squeeze(-1)

        # Residual calibration: start exactly at the frozen teacher and learn
        # only a per-segment correction (output layer is zero-init at construction).
        if use_teacher and self.cfg.get("residual_calib", True):
            t = teacher.clamp(1e-4, 1 - 1e-4)
            logits = torch.logit(t) + logits

        if return_diag:
            diag["z"] = z
        return logits, diag


class MILModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.scorer = FrameScorer(cfg)
        self.topk = max(1, int(round(float(cfg["topk_ratio"]) * int(cfg["T"]))))

    def forward(self, x, teacher=None, return_diag=False):
        logits, diag = self.scorer(x, teacher=teacher, return_diag=return_diag)
        probs = torch.sigmoid(logits)
        B, T = probs.shape
        k = min(self.topk, T)
        top, _ = torch.topk(probs, k, dim=1)
        bag = top.mean(dim=1)
        diag["logits"] = logits
        diag["bag"] = bag
        return bag, diag
