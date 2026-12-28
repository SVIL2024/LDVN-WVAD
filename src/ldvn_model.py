"""LDVN: Liquid Dynamics VAD Network for teacher-anchored WSVAD.

The liquid temporal dynamics are computed by the official `ncps` library
(MIT-HAN-Lab's Liquid Time-Constant cell, Hasani et al. 2021), NOT re-implemented
here. We use `ncps.torch.LTCCell` as the recurrent operator: an ODE-driven
liquid network whose effective time constant depends on the input.

The model is teacher-anchored: a learned l1-sparse gate weights a multi-teacher
evidence bank, a zero-initialized head adds a residual to the frozen anchor
teacher's logit, and video-level MIL BCE plus frame-level distillation provide
supervision. The bounded-state contraction of the liquid cell makes the score
robust to missing teacher evidence.

Diagnostic signals derived from the official LTC dynamics (used for the
label-free state-dynamics readout):
  (a) prediction residual  r_t   -- next-feature prediction error
  (b) dynamics drift       rho_t -- input-dependent time-constant proxy drift
  (c) state innovation     nu_t  -- hidden-state update magnitude
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import ncps.wirings as wirings
from ncps.torch import LTCCell, CfCCell


class LiquidDynamics(nn.Module):
    """Wraps an official ncps LNN cell (LTCCell or CfCCell) over a sequence."""

    def __init__(self, d, units, ode_unfolds=3, dropout=0.0,
                 cell_type="ltc", cfc_mode="pure", backbone_units=128,
                 wiring_type="fc", n_scales=1, tau_min=0.25, tau_max=16.0):
        super().__init__()
        self.units = int(units)
        self.cell_type = cell_type
        self.wiring_type = wiring_type
        self.n_scales = int(n_scales)
        self.drop = nn.Dropout(dropout)
        # Multi-scale liquid integration: parallel official LTCCells whose
        # elapsed_time spans [tau_min, tau_max] geometrically, giving each scale
        # a different effective integration horizon (Hasani et al. time constants).
        # All dynamics remain the official ncps implementation; no LNN equations
        # are re-implemented here.
        per = self.units if self.n_scales == 1 else max(8, self.units // self.n_scales)
        self.per_scale = per
        self.total_units = per * self.n_scales
        if self.n_scales == 1:
            self.elapsed = [1.0]
        else:
            self.elapsed = list(np.geomspace(float(tau_min), float(tau_max), self.n_scales))
        self.cells = nn.ModuleList()
        for _ in range(self.n_scales):
            if cell_type == "ltc":
                if wiring_type == "ncp":
                    out_size = max(4, int(round(0.3 * per)))
                    wiring = wirings.AutoNCP(per, out_size, sparsity_level=0.5)
                else:
                    wiring = wirings.FullyConnected(per, per)
                self.cells.append(LTCCell(
                    wiring, in_features=int(d), ode_unfolds=int(ode_unfolds),
                    implicit_param_constraints=True))
            elif cell_type == "cfc":
                self.cells.append(CfCCell(
                    input_size=int(d), hidden_size=per, mode=cfc_mode,
                    backbone_units=int(backbone_units), backbone_layers=1))
            else:
                raise ValueError(cell_type)

    def forward(self, z, const_gate=False):
        """z: (B,T,D) -> h: (B,T,total_units), tau_proxy: (B,T,total_units).

        The proxy is derived from the input-driven state displacement, which
        reflects the effective integration speed (inverse time constant) of the
        official LNN cell; it is read-only and never feeds back into dynamics.
        """
        B, T, _ = z.shape
        states = [z.new_zeros(B, self.per_scale) for _ in range(self.n_scales)]
        hs, proxies = [], []
        for t in range(T):
            inp = self.drop(z[:, t])
            step_h, step_p = [], []
            for s, cell in enumerate(self.cells):
                h = states[s]
                if self.cell_type == "ltc":
                    out, h_state = cell(inp, h, elapsed_time=float(self.elapsed[s]))
                    # For FullyConnected wiring the affine output matches state
                    # width (what all fc runs used); for sparse NCP wiring the
                    # output is only motor neurons, so read the full state.
                    h_new = out if self.wiring_type == "fc" else h_state
                else:
                    h_new, _ = cell(inp, h, ts=float(self.elapsed[s]))
                d_h = (h_new - h).abs()
                step_h.append(h_new)
                step_p.append(torch.log(d_h + 1e-5) if not const_gate else torch.zeros_like(d_h))
                states[s] = h_new
            hs.append(torch.cat(step_h, dim=-1))
            proxies.append(torch.cat(step_p, dim=-1))
        return torch.stack(hs, dim=1), torch.stack(proxies, dim=1)


class LDVN(nn.Module):
    """Self-contained liquid anomaly scorer with top-K MIL aggregation."""

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        d = int(cfg["d_model"])
        H = int(cfg["hidden"]) if cfg.get("hidden") else 64
        self.H = H
        self.use_teacher = bool(cfg.get("teacher_input", False))
        self.residual_calib = bool(cfg.get("residual_calib", False)) and self.use_teacher
        self.teacher_channels = int(cfg.get("n_teacher_channels", 1)) if self.use_teacher else 0
        self.adaptive_gate = bool(cfg.get("teacher_gate", False)) and self.teacher_channels > 1
        if self.adaptive_gate:
            # Learnable evidence trust for each auxiliary teacher channel (k>=1).
            # Anchor channel k=0 (DSANet) is always at full weight; residual
            # calibration and frame distillation remain anchored to it.
            gi = float(cfg.get("gate_init", -4.0))
            self.aux_gate_logits = nn.Parameter(torch.full((self.teacher_channels - 1,), gi))
        else:
            self.aux_gate_logits = None
        in_dim = 512 + self.teacher_channels if self.use_teacher else 512
        self.proj = nn.Sequential(
            nn.Linear(in_dim, d), nn.GELU(), nn.LayerNorm(d), nn.Dropout(cfg["dropout"]))
        self.dyn = LiquidDynamics(
            d, H, ode_unfolds=int(cfg.get("ode_unfolds", 3)), dropout=cfg["dropout"],
            cell_type=cfg.get("lnn_cell", "ltc"), cfc_mode=cfg.get("cfc_mode", "pure"),
            backbone_units=int(cfg.get("backbone_units", 128)),
            wiring_type=cfg.get("lnn_wiring", "fc"),
            n_scales=int(cfg.get("lnn_scales", 1)),
            tau_min=float(cfg.get("tau_min", 0.25)),
            tau_max=float(cfg.get("tau_max", 16.0)))
        # Next-feature decoder from the liquid state (self-supervised forecasting).
        self.decoder = nn.Sequential(nn.Linear(H, d), nn.GELU(), nn.Linear(d, 512))
        self.use_tau_drift = bool(cfg.get("use_tau_drift", True))
        self.use_state_innov = bool(cfg.get("use_state_innov", True))
        n_signals = 1 + int(self.use_tau_drift) + int(self.use_state_innov)
        # Discriminative head on the liquid state (same capacity as a plain MIL scorer).
        self.disc_head = nn.Sequential(nn.Linear(H, d), nn.GELU(), nn.Linear(d, 1))
        if self.residual_calib:
            # Start exactly at the frozen teacher logit; learn only a delta.
            nn.init.zeros_(self.disc_head[-1].weight)
            nn.init.zeros_(self.disc_head[-1].bias)
        vi = float(cfg.get("viol_init", 0.0))
        self.viol_w = nn.Parameter(torch.full((n_signals,), 1.0 / max(n_signals, 1)))
        self.beta = nn.Parameter(torch.tensor(vi))
        self.topk = max(1, int(round(float(cfg["topk_ratio"]) * int(cfg["T"]))))
        self.const_gate = bool(cfg.get("const_tau", False))

    def forward(self, x, teacher=None, return_diag=False):
        t_anchor = None
        if self.use_teacher and teacher is not None:
            if teacher.dim() == 2:
                t_anchor = teacher
                x_in = torch.cat([x, teacher.unsqueeze(-1)], dim=-1)
            else:
                t_anchor = teacher[..., 0]   # residual anchored to strongest teacher (dsanet)
                t_in = teacher
                if self.adaptive_gate:
                    gate = torch.sigmoid(self.aux_gate_logits).view(1, 1, -1)
                    t_in = torch.cat([teacher[..., :1], teacher[..., 1:] * gate], dim=-1)
                x_in = torch.cat([x, t_in], dim=-1)
        else:
            x_in = x
        z = self.proj(x_in)                                # (B,T,d)
        B, T, _ = z.shape
        H, proxy = self.dyn(z, const_gate=self.const_gate) # (B,T,H), (B,T,H)

        # (a) next-feature prediction residual (cosine distance)
        pred = F.normalize(self.decoder(H[:, :-1]), dim=-1)
        r = 1.0 - (pred * x[:, 1:]).sum(-1)                # (B,T-1)

        # (b) LTC dynamics drift: temporal change of the time-constant proxy
        g = proxy.mean(-1)                                 # (B,T)
        rho = (g[:, 1:] - g[:, :-1]).abs()                 # (B,T-1)

        # (c) state innovation magnitude
        nu = (H[:, 1:] - H[:, :-1]).norm(dim=-1) / (H.shape[-1] ** 0.5)

        dims = [r]
        names = ["r"]
        if self.use_tau_drift:
            dims.append(rho)
            names.append("dynamics_drift")
        if self.use_state_innov:
            dims.append(nu)
            names.append("nu")
        v = dims[0].unsqueeze(-1) if len(dims) == 1 else torch.stack(dims, dim=-1)

        s_disc = self.disc_head(H).squeeze(-1)             # (B,T)
        vm = v.mean(dim=(0, 1), keepdim=True)
        vs = v.std(dim=(0, 1), keepdim=True).clamp(min=1e-6)
        vz = (v - vm) / vs
        viol = (vz * self.viol_w.view(1, 1, -1)).sum(-1)
        s_viol = F.pad(self.beta * viol, (1, 0))
        logits = s_disc + s_viol
        if self.use_teacher and t_anchor is not None and self.residual_calib:
            t = t_anchor.clamp(1e-4, 1 - 1e-4)
            logits = torch.logit(t) + logits

        probs = torch.sigmoid(logits)
        k = min(self.topk, T)
        top, _ = torch.topk(probs, k, dim=1)
        bag = top.mean(dim=1)
        diag = {"logits": logits, "bag": bag, "r": r, "rho": rho, "nu": nu,
                "gate": proxy, "h": H, "signal_names": names,
                "viol_w": self.viol_w, "beta": self.beta,
                "aux_gate": (torch.sigmoid(self.aux_gate_logits).detach()
                             if self.adaptive_gate else None)}
        return bag, diag
