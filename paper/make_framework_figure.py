#!/usr/bin/env python3
"""LDVN main method framework diagram — academic, diagram-driven forward pipeline.

Single hero panel (schematic-led). The figure is a clean left-to-right method
flow (Inputs -> learned l1 gate -> liquid-state temporal backbone -> residual
anchor & top-k MIL), with each stage illustrated by a matching visual glyph
rather than prose or formula blocks. Robustness/drift semantics are folded into
the liquid backbone stage (bounded-state band under teacher blackout; read-only
drift tap from H_t) so the overview stays a pure method diagram. Aligned 1:1
with paper/main.tex Section 3 (Method) and the exact main-method configuration:

  A Inputs        : T=128 segments of 512-d CLIP features (tile strip) + K=4 frozen
                    teacher score curves (ch0 = DSANet anchor; ch1..3 = ReBA,
                    VadCLIP-CBS15, VadCLIP-default; min-max scaled for k>=1)
  B ℓ1 gate       : single learned gate g_k = sigmoid(gamma_k), lambda_g = 0.03;
                    anchor full weight (g_0 = 1), auxiliary near-closed (~0.02-0.04);
                    CLIP stream bypasses the gate
  C Liquid backbone: projection MLP -> 64-unit conductance-based liquid cell with
                    sparse structured wiring (sparsity=0.5, 19/64/19 units);
                    sparse wiring graph + bounded-state band ||h||_inf <= E_max
                    (E_max = 1.077 on UCF, 1.092 on XD) with blackout deviations
                    saturating at Delta_e/(1-rho), plus a read-only drift tap rho_t
                    from the state H_t
  D Residual      : zero-initialized discriminative head gives residual Delta_t
                    on logit(q^(0)); top-k (k=13) MIL aggregation -> bag score

Curves are deterministic illustrative schematics (smooth analytic functions),
with exact annotation values taken from result JSONs; no fabricated metrics.
"""
import os
import sys
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Circle

# --- Mandatory font + editable-text rules -------------------------------------
mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans", "Liberation Sans"],
    "svg.fonttype": "none",      # editable SVG text
    "pdf.fonttype": 42,          # editable TrueType PDF text
    "font.size": 8,
    "mathtext.fontset": "dejavusans",
})

# --- Restrained, publication palette (nature-figure PALETTE) -------------------
BLUE = "#0F4D92"       # frozen / pretrained inputs
BLUE_SOFT = "#E8F0FA"
TEAL = "#1F7A73"       # learned trainable modules (LDVN)
TEAL_SOFT = "#E4F2F0"
TEAL_MID = "#6FB3A8"
RED = "#B64342"        # anchor / bounded-state theory
RED_SOFT = "#FBECEB"
GRAY = "#4D4D4D"       # objectives / diagnostics
GRAY_SOFT = "#F2F2F2"
GRAY_LIGHT = "#C9C9C9"
OUTLINE = "#3A3A3A"
ARROW = "#555555"

HERE = os.path.dirname(os.path.abspath(__file__))


# --------------------------------------------------------------------------- #
# Drawing helpers (all coordinates in millimetres, 1 unit = 1 mm)
# --------------------------------------------------------------------------- #
def panel(ax, x, y, w, h, title, fc, ec, title_fs=8.2, lw=1.1):
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.0,rounding_size=1.4",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=2))
    ax.text(x + w / 2, y + h - 2.9, title, ha="center", va="center",
            fontsize=title_fs, fontweight="bold", color=ec, zorder=7)


def txt(ax, x, y, s, fs=7.4, color=OUTLINE, ha="center", va="center",
        weight="normal", zorder=8):
    ax.text(x, y, s, ha=ha, va=va, fontsize=fs, color=color,
            fontweight=weight, zorder=zorder)


def rect(ax, x, y, w, h, fc, ec="none", lw=0.8, zorder=3):
    ax.add_patch(Rectangle((x, y), w, h, facecolor=fc, edgecolor=ec,
                           linewidth=lw, zorder=zorder))


def arrow(ax, x1, y1, x2, y2, color=ARROW, lw=1.3, ls="-", style="-|>", ms=10,
          zorder=1):
    ax.add_patch(FancyArrowPatch(
        (x1, y1), (x2, y2), arrowstyle=style, mutation_scale=ms,
        linewidth=lw, linestyle=ls, color=color, zorder=zorder))


def curve(ax, bx, by, bw, bh, xs, ys, color, lw=1.7, ls="-", zorder=5):
    px = [bx + t * bw for t in xs]
    py = [by + v * bh for v in ys]
    ax.plot(px, py, color=color, lw=lw, ls=ls, zorder=zorder,
            solid_capstyle="round")


def dashed_hline(ax, bx, by, bw, v, color, lw=1.0, ls="--", zorder=4):
    ax.plot([bx, bx + bw], [by + v, by + v], color=color, lw=lw, ls=ls,
            zorder=zorder)


def badge(ax, x, y, num, color=RED, r=1.85):
    """Numbered innovation marker (circled digit) tied to a contribution."""
    ax.add_patch(Circle((x, y), r, facecolor=color, edgecolor="white",
                        linewidth=0.8, zorder=9))
    ax.text(x, y, str(num), ha="center", va="center", fontsize=7.4,
            fontweight="bold", color="white", zorder=10)


def main():
    width_mm = 183.0
    height_mm = 106.0
    fig = plt.figure(figsize=(width_mm / 25.4, height_mm / 25.4))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 183)
    ax.set_ylim(0, 106)
    ax.axis("off")

    t = np.linspace(0.0, 1.0, 120)
    bump = np.exp(-((t - 0.62) / 0.11) ** 2)
    q0 = np.clip(0.08 + 0.84 * bump + 0.025 * np.sin(18 * t), 0.02, 0.98)
    q1 = np.clip(0.14 + 0.56 * bump + 0.045 * np.sin(23 * t + 1), 0.02, 0.98)
    q2 = np.clip(0.11 + 0.46 * bump + 0.040 * np.sin(17 * t + 2), 0.02, 0.98)
    q3 = np.clip(0.17 + 0.40 * bump + 0.055 * np.sin(29 * t + 3), 0.02, 0.98)

    def node_col(cx, ys, col, r=1.0):
        for yy in ys:
            ax.add_patch(Circle((cx, yy), r, facecolor=col, edgecolor="white",
                                linewidth=0.5, zorder=6))
        return ys

    # Panels occupy y = 14..96 (h = 82); footer legend at y = 4.
    Y0, H = 14.0, 82.0

    # =========================================================================
    # A. INPUTS  (x = 2..42)
    # =========================================================================
    panel(ax, 2, Y0, 40, H, "Inputs", GRAY_SOFT, OUTLINE)
    # A1: CLIP segment tile strip
    rect(ax, 4, 72, 36, 19, "#FFFFFF", BLUE, 0.8)
    txt(ax, 22, 88.2, "512-d CLIP features  $x_t$", fs=7.8, color=BLUE,
        weight="bold")
    n_tiles = 20
    tw = 32.0 / n_tiles
    for i in range(n_tiles):
        anom = 11 <= i <= 15
        fc = RED if anom else (BLUE if i % 2 == 0 else BLUE_SOFT)
        rect(ax, 6 + i * tw, 77.2, tw - 0.45, 7.0, fc, "white", 0.3)
    txt(ax, 22, 74.2, "$T=128$ segs, red=anom.", fs=7.2, color=GRAY)
    # A2: 4 frozen teacher score curves
    rect(ax, 4, 16.5, 36, 53.5, "#FFFFFF", BLUE, 0.8)
    txt(ax, 22, 67.5, "Frozen teacher bank ($K=4$)", fs=7.2, color=BLUE,
        weight="bold")
    gx, gy, gw, gh = 6.0, 25.0, 26.0, 39.0
    rect(ax, gx, gy, gw, gh, "#FAFBFD", GRAY_LIGHT, 0.5)
    for qs, col, lw in ((q3, "#9DBBD8", 1.0), (q2, "#6FA3D2", 1.1),
                        (q1, "#3B7DC0", 1.2), (q0, RED, 2.0)):
        curve(ax, gx, gy, gw, gh, t, qs, col, lw)
    for j, (lab, col) in enumerate([("c0", RED), ("c1", "#3B7DC0"),
                                    ("c2", "#6FA3D2"), ("c3", "#9DBBD8")]):
        yy = 60.0 - j * 4.0
        rect(ax, 34.0, yy - 0.6, 2.4, 1.2, col)
        txt(ax, 38.2, yy, lab, fs=7.2, color=col, ha="center")
    txt(ax, 22, 22.0, "c0 = DSANet; c1-3 min-max", fs=7.0, color=GRAY)
    txt(ax, 22, 18.2, "train: $+\\sigma=0.05$ noise", fs=6.8, color=GRAY)

    # =========================================================================
    # B. LEARNED ℓ1 GATE  (x = 45..78)
    # =========================================================================
    panel(ax, 45, Y0, 33, H, "Learned $\\ell_1$ gate", TEAL_SOFT, TEAL)
    badge(ax, 48.2, 92.6, 1, color=TEAL)
    txt(ax, 61.5, 88.6, "single gate, aux only", fs=7.2, color=GRAY)
    bx0, bw0 = 55.0, 19.5
    gate_vals = [("anchor", 1.00, RED), ("aux 1", 0.03, TEAL),
                 ("aux 2", 0.025, TEAL), ("aux 3", 0.035, TEAL)]
    for j, (lab, val, col) in enumerate(gate_vals):
        yy = 81.0 - j * 6.0
        txt(ax, 53.5, yy, lab, fs=7.0, color=col, ha="right")
        rect(ax, bx0, yy - 1.5, bw0, 3.0, "#FFFFFF", GRAY_LIGHT, 0.4)
        rect(ax, bx0, yy - 1.5, max(bw0 * val, 0.9), 3.0, col)
    txt(ax, 61.5, 55.0, "$\\lambda_g=0.03$", fs=7.8, color=GRAY)
    txt(ax, 61.5, 50.5, "$g_k\\approx0.02$--$0.04$", fs=7.6, color=GRAY)
    gx2, gy2, gw2, gh2 = 50.0, 30.0, 23.0, 15.0
    rect(ax, gx2, gy2, gw2, gh2, "#FFFFFF", GRAY_LIGHT, 0.5)
    ss = np.linspace(0, 1, 60)
    curve(ax, gx2, gy2, gw2, gh2, ss, 1 / (1 + np.exp(-10 * (ss - 0.5))),
          TEAL, 1.6)
    dashed_hline(ax, gx2, gy2, gw2, 0.03, RED, 0.9, ":")
    txt(ax, 61.5, 26.2, "$g_k=\\sigma(\\gamma_k)$", fs=7.8, color=TEAL)
    txt(ax, 61.5, 20.5, "anchor kept at full weight", fs=7.0, color=RED)

    # =========================================================================
    # C. LIQUID-STATE TEMPORAL BACKBONE  (hero, x = 81..135)
    # =========================================================================
    panel(ax, 81, Y0, 54, H, "Liquid-state temporal backbone", TEAL_SOFT, TEAL,
          title_fs=8.4, lw=1.5)
    txt(ax, 108, 88.6, "conductance liquid cell, sparse ($s=0.5$)", fs=7.8,
        color=TEAL, weight="bold")
    # C1: small projection MLP glyph (left)
    l1 = node_col(86.0, [82, 77, 72, 67, 62], BLUE)
    l2 = node_col(90.0, [79.5, 74.5, 69.5, 64.5], TEAL_MID)
    l3 = node_col(94.0, [77, 72, 67], TEAL)
    for a, ya in enumerate(l1):
        for b, yb in enumerate(l2):
            if (a + b) % 2 == 0:
                ax.plot([86.0, 90.0], [ya, yb], color=GRAY_LIGHT, lw=0.5,
                        zorder=4)
    for a, ya in enumerate(l2):
        for b, yb in enumerate(l3):
            ax.plot([90.0, 94.0], [ya, yb], color=GRAY_LIGHT, lw=0.5, zorder=4)
    txt(ax, 90.0, 57.5, "MLP $\\to z_t$", fs=7.2, color=GRAY)
    # C2: sparse liquid wiring graph (right)
    gx3, gy3, gw3, gh3 = 99.0, 58.0, 32.0, 27.0
    rect(ax, gx3, gy3, gw3, gh3, "#FFFFFF", GRAY_LIGHT, 0.5)
    xs_s, xs_i, xs_m = 103.0, 114.0, 126.0
    ys_s = [gy3 + gh3 * v for v in (0.18, 0.40, 0.62, 0.84)]
    ys_i = [gy3 + gh3 * v for v in (0.12, 0.30, 0.48, 0.66, 0.86)]
    ys_m = [gy3 + gh3 * v for v in (0.28, 0.52, 0.76)]
    e_si = [(0, 0), (0, 2), (1, 1), (1, 3), (2, 2), (2, 4), (3, 0), (3, 3)]
    e_ii = [(0, 2), (1, 3), (2, 1), (2, 4), (3, 2)]
    e_im = [(0, 0), (1, 1), (2, 0), (2, 2), (3, 1), (4, 2)]
    for a, b in e_si:
        ax.plot([xs_s, xs_i], [ys_s[a], ys_i[b]], color="#B8CFC9", lw=0.65,
                zorder=4)
    for a, b in e_ii:
        ax.plot([xs_i, xs_i], [ys_i[a], ys_i[b]], color="#B8CFC9", lw=0.55,
                zorder=4)
    for a, b in e_im:
        ax.plot([xs_i, xs_m], [ys_i[a], ys_m[b]], color="#B8CFC9", lw=0.65,
                zorder=4)
    node_col(xs_s, ys_s, BLUE, 1.1)
    node_col(xs_i, ys_i, TEAL, 1.1)
    node_col(xs_m, ys_m, RED, 1.2)
    txt(ax, 115.0, 55.7, "sparse liquid wiring", fs=7.0, color=GRAY)
    # C3: bounded-state band under teacher blackout (folds in robustness)
    badge(ax, 84.2, 50.5, 2, color=RED)
    txt(ax, 109, 50.5, "teacher blackout $\\to$ bounded state", fs=7.4,
        color=RED, weight="bold")
    bx3, by3, bw3, bh3 = 84.5, 31.0, 47.0, 16.5
    rect(ax, bx3, by3, bw3, bh3, "#FFFFFF", GRAY_LIGHT, 0.5)
    dashed_hline(ax, bx3, by3, bw3, 0.86, RED, 0.9, "--")
    dashed_hline(ax, bx3, by3, bw3, 0.14, RED, 0.9, "--")
    ht = 0.5 + 0.26 * np.sin(11 * t) * np.exp(-0.8 * t) + 0.07 * np.sin(31 * t)
    curve(ax, bx3, by3, bw3, bh3, t, np.clip(ht, 0.0, 1.0), TEAL, 1.6)
    txt(ax, 108, 27.8, "$\\|h_t\\|_\\infty\\leq E_{\\max}=1.077$; "
        "$\\Delta_e/(1-\\rho)$", fs=7.2, color=RED)
    # read-only dynamics-drift tap from H_t (folds in drift diagnostic)
    arrow(ax, 108, 25.0, 108, 22.2, color=GRAY, lw=1.0, ls="--", ms=8)
    badge(ax, 84.2, 19.3, 3, color=GRAY)
    txt(ax, 109, 19.3, "read-only drift  $\\rho_t$ from $H_t$", fs=7.2,
        color=GRAY)

    # =========================================================================
    # D. RESIDUAL ANCHOR + TOP-k MIL  (x = 138..181)
    # =========================================================================
    panel(ax, 138, Y0, 43, H, "Residual anchor & Top-$k$ MIL",
          RED_SOFT, RED, title_fs=8.0)
    rect(ax, 140, 59, 39, 27, "#FFFFFF", GRAY_LIGHT, 0.5)
    txt(ax, 159.5, 83.4, "zero-init residual on  $\\mathrm{logit}(q^{(0)})$",
        fs=7.2, color=RED)
    dx, dy, dw, dh = 141.5, 61.0, 36.0, 20.0
    curve(ax, dx, dy, dw, dh, t, q0, "#B0B0B0", 1.2, "--")
    s_final = np.clip(q0 + 0.12 * bump - 0.04 * np.sin(14 * t), 0.02, 0.99)
    curve(ax, dx, dy, dw, dh, t, s_final, RED, 1.8)
    txt(ax, 159.5, 56.2, "$s_t=\\mathrm{logit}(q^{(0)})+\\Delta_t$", fs=7.4,
        color=RED, weight="bold")
    rect(ax, 140, 30.5, 39, 22.5, "#FFFFFF", GRAY_LIGHT, 0.5)
    txt(ax, 159.5, 50.2, "top-$k$ selection  ($k=13$)", fs=7.4, color=GRAY)
    nb = 20
    vals = np.clip(0.15 + 0.80 * np.exp(-((np.arange(nb) - 12.5) / 2.4) ** 2)
                   + 0.09 * np.sin(np.arange(nb) * 1.7), 0.05, 0.98)
    top = set(range(10, 16))
    bwid = 34.0 / nb
    for i, v in enumerate(vals):
        rect(ax, 142.5 + i * bwid, 32.0, bwid - 0.5, 15.5 * v,
             RED if i in top else GRAY_LIGHT)
    txt(ax, 159.5, 27.4, "bag score = mean(top-$k$)", fs=7.4, color=GRAY)
    txt(ax, 159.5, 19.8, "$\\mathcal{L}=\\mathcal{L}_{\\mathrm{bag}}+0.1"
        "\\mathcal{L}_{\\mathrm{frame}}+0.03\\sum_{k\\geq1} g_k$", fs=7.4,
        color=GRAY)

    # =========================================================================
    # MAIN FORWARD ARROWS (bold, high-contrast inter-module connectors)
    # =========================================================================
    # A (CLIP) bypass over B into C's MLP
    arrow(ax, 40.0, 81.5, 43.5, 81.5, color=BLUE, lw=1.6, ms=13, zorder=6,
          style="-")
    arrow(ax, 43.5, 81.5, 43.5, 100.5, color=BLUE, lw=1.6, ms=13, zorder=6,
          style="-")
    arrow(ax, 43.5, 100.5, 90.0, 100.5, color=BLUE, lw=1.6, ms=13, zorder=6,
          style="-")
    arrow(ax, 90.0, 100.5, 90.0, 96.0, color=BLUE, lw=1.6, ms=16, zorder=6)
    txt(ax, 66.0, 102.2, "$x_t$ (512-d) bypasses gate", fs=7.4, color=BLUE)
    # Main inter-module arrows aligned on the vertical midline of all panels
    mid = Y0 + H / 2  # 55.0 mm
    # A (teachers) -> B gate
    arrow(ax, 41.6, mid, 45.4, mid, color=BLUE, lw=2.4, ms=20, zorder=6)
    # B gate -> C MLP
    arrow(ax, 77.6, mid, 81.4, mid, color=TEAL, lw=2.4, ms=20, zorder=6)
    # C -> D
    arrow(ax, 134.6, mid, 138.4, mid, color=RED, lw=2.4, ms=20, zorder=6)

    # =========================================================================
    # FOOTER: color key + three-contribution novelty strip
    # =========================================================================
    ky = 8.2
    items = [(3.0, BLUE_SOFT, BLUE, "Frozen / pretrained input"),
             (51.0, TEAL_SOFT, TEAL, "Learned LDVN module"),
             (98.0, RED_SOFT, RED, "DSANet anchor / bounded-state theory"),
             (150.0, GRAY_SOFT, OUTLINE, "Objective / diagnostic")]
    for x0, fc, ec, lab in items:
        rect(ax, x0, ky - 1.3, 4.0, 2.6, fc, ec, 0.9)
        txt(ax, x0 + 5.2, ky, lab, fs=6.9, color=OUTLINE, ha="left")

    # novelty/innovation strip (numbered badges map to the 3 contributions)
    ny = 3.0
    nov = [(3.0, 1, TEAL, "Unified LDVN: liquid backbone + learned gate, one setup"),
           (68.0, 2, RED, "Bounded-state contraction error bound"),
           (114.0, 3, GRAY, "Bounded-GRU control + label-free drift")]
    for x0, num, col, lab in nov:
        badge(ax, x0 + 1.85, ny, num, color=col, r=1.85)
        txt(ax, x0 + 5.0, ny, lab, fs=6.6, color=OUTLINE, ha="left")

    # --- Render-time alignment gate (single-panel schematic -> NOT APPLICABLE) -
    sys.path.insert(0, r"C:\Users\Administrator\.workbuddy-ai\skills\nature-figure\scripts")
    from audit_panel_alignment import require_matplotlib_panel_alignment
    require_matplotlib_panel_alignment(
        fig,
        json_out=os.path.join(HERE, "framework.alignment.json"),
        overlay_svg=os.path.join(HERE, "framework.alignment.svg"),
        tolerance_pt=1.5,
        gutter_tolerance_pt=1.5,
        strict=True,
    )

    # --- Export (SVG primary, PDF + TIFF secondary) ---------------------------
    svg = os.path.join(HERE, "framework.svg")
    pdf = os.path.join(HERE, "framework.pdf")
    tiff = os.path.join(HERE, "framework.tiff")
    png = os.path.join(HERE, "framework_preview.png")
    fig.savefig(svg, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf, bbox_inches="tight", facecolor="white")
    fig.savefig(tiff, dpi=600, bbox_inches="tight", facecolor="white")
    fig.savefig(png, dpi=600, bbox_inches="tight", facecolor="white")
    for p in (svg, pdf, tiff, png):
        print("saved", p)


if __name__ == "__main__":
    main()
