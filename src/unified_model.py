"""Unified same-protocol comparison harness for teacher-anchored WSVAD.

All backbones (linear / GRU / Transformer / official ncps LTC+NCP) share the
identical input, evidence bank, residual calibration, top-k MIL aggregation and
parameter budget. Only the temporal operator and the evidence-gating rule vary.

Principled evidence gating (no learned l1 knob):
  consensus reliability gating -- each auxiliary teacher channel is weighted by
  its per-segment agreement with the anchor (DSANet) stream,
      r_k(t) = exp(-|q_k(t) - q_0(t)| / sigma),
  so channels that contradict the anchor are automatically down-weighted. This
  is deterministic, has no dataset-specific tuning, and is computed from the
  evidence itself (cross-teacher consensus). Optionally the same disagreement
  modulates the official LTCCell's elapsed_time (input-dependent integration
  horizon -- the defining property of liquid networks, via the library API).
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import ncps.wirings as wirings
from ncps.torch import LTCCell


class OfficialLTCBackbone(nn.Module):
    """Official ncps LTCCell(+AutoNCP) over a sequence, with optional
    evidence-adaptive integration horizon via the cell's elapsed_time API."""

    def __init__(self, d, units, ode_unfolds=3, dropout=0.0, wiring_type="ncp",
                 adaptive_elapsed=False):
        super().__init__()
        self.units = int(units)
        self.wiring_type = wiring_type
        self.adaptive_elapsed = bool(adaptive_elapsed)
        self.drop = nn.Dropout(dropout)
        if wiring_type == "ncp":
            out_size = max(4, int(round(0.3 * units)))
            wiring = wirings.AutoNCP(units, out_size, sparsity_level=0.5)
        else:
            wiring = wirings.FullyConnected(units, units)
        self.cell = LTCCell(wiring, in_features=int(d),
                            ode_unfolds=int(ode_unfolds),
                            implicit_param_constraints=True)
        if self.adaptive_elapsed:
            # Maps per-segment evidence disagreement -> elapsed_time multiplier
            # in [elapsed_min, elapsed_max]; shorter horizon when teachers disagree.
            self.elapsed_net = nn.Sequential(
                nn.Linear(1, 16), nn.GELU(), nn.Linear(16, 1), nn.Sigmoid())
            nn.init.zeros_(self.elapsed_net[2].weight)
            nn.init.zeros_(self.elapsed_net[2].bias)

    def forward(self, z, disagreement=None):
        # z: (B,T,d), disagreement: (B,T) in [0,1] or None
        B, T, _ = z.shape
        h = z.new_zeros(B, self.units)
        states = []
        for t in range(T):
            inp = self.drop(z[:, t])
            if self.adaptive_elapsed and disagreement is not None:
                # Official ncps requires scalar elapsed_time; derive one scalar
                # from the batch-mean evidence disagreement at this step.
                dbar = disagreement[:, t:t + 1].mean().unsqueeze(0).unsqueeze(-1)
                dt = 0.5 + 1.5 * (1.0 - self.elapsed_net(dbar).squeeze())  # scalar
            else:
                dt = 1.0
            out, h_state = self.cell(inp, h, elapsed_time=dt)
            h = out if self.wiring_type == "fc" else h_state
            states.append(h)
        return torch.stack(states, dim=1)  # (B,T,units)


class UnifiedScorer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.backbone = cfg.get("backbone", "ltc_ncp")
        self.gate_mode = cfg.get("gate_mode", "consensus")
        self.sigma = float(cfg.get("gate_sigma", 0.2))
        self.K = int(cfg.get("n_teacher_channels", 4))
        self.gate_l1 = float(cfg.get("gate_l1", 0.0))
        if self.gate_mode == "learned" and self.K > 1:
            self.register_parameter(
                "aux_gate_logits",
                nn.Parameter(torch.full((self.K - 1,), float(cfg.get("gate_init", -2.0)))))
        else:
            self.aux_gate_logits = None
        d = int(cfg.get("d_model", 128))
        H = int(cfg.get("hidden", 64))
        drop = float(cfg.get("dropout", 0.1))
        in_dim = 512 + self.K
        self.proj = nn.Sequential(
            nn.Linear(in_dim, d), nn.GELU(), nn.LayerNorm(d), nn.Dropout(drop))

        # Readout head with zero-init final layer -> starts at teacher.
        if self.backbone in ("linear", "transformer", "gru", "gru_bounded", "lstm"):
            out_dim = d
        else:
            out_dim = H
        self.head = nn.Sequential(nn.Linear(out_dim, d), nn.GELU(), nn.Linear(d, 1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

        if self.backbone == "linear":
            self.temporal = None
        elif self.backbone == "gru":
            self.temporal = nn.GRU(d, d, batch_first=True)
        elif self.backbone == "gru_bounded":
            # Bounded-state recurrent control: identical GRU operator, with the
            # hidden state projected each step onto ||h||_inf <= B via
            # h <- B * tanh(h / B). Isolates the effect of a hard state bound
            # (structurally analogous to LDVN's reversal-potential bound) from
            # the conductance/convex-combination dynamics of the liquid cell.
            self.temporal = nn.GRU(d, d, batch_first=True)
            self.state_bound = float(cfg.get("state_bound", 1.077))
        elif self.backbone == "lstm":
            # Capacity-matched gated recurrent control: same hidden width and
            # protocol as the GRU row (unbounded additive cell state, no clip).
            self.temporal = nn.LSTM(d, d, batch_first=True)
        elif self.backbone == "transformer":
            layer = nn.TransformerEncoderLayer(
                d_model=d, nhead=int(cfg.get("nhead", 4)), dim_feedforward=2 * d,
                dropout=drop, activation="gelu", batch_first=True, norm_first=True)
            self.temporal = nn.TransformerEncoder(layer, num_layers=int(cfg.get("layers", 2)))
        elif self.backbone in ("ltc_ncp", "ltc_fc"):
            self.temporal = OfficialLTCBackbone(
                d, H, ode_unfolds=int(cfg.get("ode_unfolds", 3)), dropout=drop,
                wiring_type=("ncp" if self.backbone == "ltc_ncp" else "fc"),
                adaptive_elapsed=bool(cfg.get("adaptive_elapsed", False)))
        else:
            raise ValueError(self.backbone)
        self.topk = max(1, int(round(float(cfg.get("topk_ratio", 0.1)) * int(cfg["T"]))))
        # Optional input-dependent evidence integration: each backbone's own
        # state h_t produces the integration rate of the teacher evidence,
        # q~_t = a_t * q_t + (1 - a_t) * q~_{t-1}, a_t = sigmoid(w.h_t + b).
        # The seed anchor q~_0 starts at the teacher so training begins at the
        # teacher's own ranking. Available symmetrically to all backbones.
        self.liquid_anchor = bool(cfg.get("liquid_anchor", False))
        if self.liquid_anchor:
            self.alpha_net = nn.Sequential(nn.Linear(out_dim, 1), nn.Sigmoid())
            nn.init.zeros_(self.alpha_net[0].weight)
            nn.init.constant_(self.alpha_net[0].bias, 0.0)  # a_t = 0.5 at init

    def _gate_evidence(self, teacher):
        """teacher: (B,T,K) -> (gated (B,T,K), disagreement (B,T))"""
        anchor = teacher[..., 0:1]
        if self.gate_mode == "none" or self.K == 1:
            return teacher, torch.zeros(teacher.shape[:2], device=teacher.device)
        diff = (teacher[..., 1:] - anchor).abs()  # (B,T,K-1)
        if self.gate_mode == "consensus":
            # Per-segment consensus reliability as a function of disagreement.
            w = torch.exp(-diff / self.sigma)       # (B,T,K-1)
            t_in = torch.cat([anchor, teacher[..., 1:] * w], dim=-1)
            dis = diff.mean(-1)                     # (B,T)
        elif self.gate_mode == "soft_consensus":
            # Normalized reliability across aux channels (sum to 1).
            w = torch.exp(-diff / self.sigma)
            w = w / w.sum(-1, keepdim=True).clamp(min=1e-6)
            t_in = torch.cat([anchor, teacher[..., 1:] * w], dim=-1)
            dis = diff.mean(-1)
        elif self.gate_mode == "learned":
            # Legacy learned sigmoid gate (for matched comparison only).
            g = torch.sigmoid(self.aux_gate_logits).view(1, 1, -1)
            t_in = torch.cat([anchor, teacher[..., 1:] * g], dim=-1)
            dis = diff.mean(-1)
        else:
            raise ValueError(self.gate_mode)
        return t_in, dis

    def forward(self, x, teacher=None, return_diag=False):
        # x: (B,T,512); teacher: (B,T,K) or (B,T) single-channel probability stream
        if teacher is not None and teacher.dim() == 2:
            teacher = teacher.unsqueeze(-1)
        t_in, dis = self._gate_evidence(teacher)
        z = self.proj(torch.cat([x, t_in], dim=-1))
        if self.backbone == "linear":
            h = z
        elif self.backbone == "transformer":
            h = self.temporal(z)
        elif self.backbone == "gru":
            h, _ = self.temporal(z)
        elif self.backbone == "lstm":
            h, _ = self.temporal(z)
        elif self.backbone == "gru_bounded":
            # Step through the same GRU with a hard per-step state bound.
            B, T, _ = z.shape
            h_cur = z.new_zeros(1, B, self.cfg["d_model"])
            hs = []
            for t in range(T):
                _, h_cur = self.temporal(z[:, t:t + 1], h_cur)
                h_cur = self.state_bound * torch.tanh(h_cur / self.state_bound)
                hs.append(h_cur.squeeze(0))
            h = torch.stack(hs, dim=1)
        else:
            h = self.temporal(z, disagreement=dis)
        logits = self.head(h).squeeze(-1)                 # (B,T)
        t = teacher[..., 0].clamp(1e-4, 1 - 1e-4)         # (B,T) anchor prob
        if self.liquid_anchor:
            # Input-dependent temporal integration of the teacher evidence:
            # the backbone's own state controls the integration rate a_t.
            a = self.alpha_net(h).squeeze(-1)              # (B,T) in (0,1)
            B, T = t.shape
            q_tilde = t.new_zeros(B)
            qs = []
            for i in range(T):
                q_tilde = a[:, i] * t[:, i] + (1.0 - a[:, i]) * q_tilde
                qs.append(q_tilde)
            t_eff = torch.stack(qs, dim=1).clamp(1e-4, 1 - 1e-4)
            logits = torch.logit(t_eff) + logits
        else:
            logits = torch.logit(t) + logits               # residual calibration
        probs = torch.sigmoid(logits)
        k = min(self.topk, probs.shape[1])
        top, _ = torch.topk(probs, k, dim=1)
        bag = top.mean(dim=1)
        diag = {"logits": logits, "bag": bag, "disagreement": dis,
                "h": h}
        return bag, diag
