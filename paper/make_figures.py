"""Generate paper figures from result JSON files (LDVN: clean gain + theory + robustness)."""
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
PAPER = os.path.join(ROOT, "paper")
ROB = os.path.join(RES, "robust")


def load_struct(corrupt, dataset, tag, key="auc"):
    p = os.path.join(ROB, f"struct_{corrupt}_{dataset}_{tag}.json")
    if not os.path.exists(p):
        return None
    d = json.load(open(p))
    return [r["level"] for r in d["levels"]], [r[key] for r in d["levels"]]


def fig_main_results():
    """PRIMARY: blackout degradation under the single learned-l1 gate."""
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.5))
    series = [
        ("l1cmp_linear",      "Linear + anchor",  "#377eb8", "o-"),
        ("l1cmp_gru",         "GRU + anchor",     "#6baed6", "^-"),
        ("l1cmp_lstm",        "LSTM + anchor",    "#ff7f00", "x-"),
        ("l1cmp_gru_bounded", "GRU (bounded state)", "#31a354", "v-"),
        ("l1cmp_transformer", "Transformer + anchor", "#984ea3", "d-"),
        ("l1_gate",           "LDVN (liquid)", "#e41a1c", "s-"),
    ]
    for ax, ds, key, title, ylim in zip(
        axes, ("ucf", "xd"), ("auc", "ap"),
        ("UCF-Crime (frame AUC)", "XD-Violence (frame AP)"),
        ((0.79, 0.91), (0.70, 0.89))
    ):
        for tag, label, color, marker in series:
            dat = load_struct("blackout", ds, tag, key)
            if dat is None:
                continue
            x, y = dat
            lw = 2.4 if tag == "l1_gate" else 1.4
            ax.plot(x, y, marker, color=color, lw=lw, ms=4.5, label=label)
        ax.set_xlabel("Teacher-evidence blackout fraction", fontsize=9)
        ax.set_ylabel("Frame-level " + ("AUC" if key == "auc" else "AP"), fontsize=9)
        ax.set_ylim(*ylim)
        ax.grid(alpha=0.3)
        ax.set_title(title, fontsize=10)
    axes[1].legend(fontsize=7.5, loc="lower left", framealpha=0.9)
    fig.tight_layout()
    p = os.path.join(PAPER, "main_results.pdf")
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    print("saved", p)


def fig_theory_bound():
    """Verify the bounded-state contraction / saturation bound and its score corollary."""
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.2))
    for ax, ds, title in zip(axes, ("ucf", "xd"),
                             ("UCF-Crime", "XD-Violence")):
        p = os.path.join(ROB, f"ltc_bound_{ds}_l1_gate.json")
        if not os.path.exists(p):
            continue
        d = json.load(open(p))
        ks = sorted(int(k) for k in d["dev_vs_depth"])
        ys = [d["dev_vs_depth"][str(k)] for k in ks]
        De = d["fit_Delta_e"]
        ax.plot(ks, ys, "o-", color="#e41a1c", lw=1.8, ms=5,
                label=r"measured $\|h'_t-h_t\|$")
        ax.axhline(De, color="#377eb8", ls="--", lw=1.6,
                   label=f"fitted saturation $\\Delta_e\\approx${De:.2f}")
        ax.set_xlabel("Blackout gap length $L$ (segments)", fontsize=9)
        ax.set_ylabel("State deviation $\\|h'_t-h_t\\|$", fontsize=9)
        ax.set_ylim(0, max(ys) * 1.25)
        ax.grid(alpha=0.3)
        ax.set_title(f"{title}: $\\alpha$ mean {d['alpha_clean_mean']:.2f}, "
                     f"$\\rho_{{95}}$ {d['alpha_black_p95']:.2f}", fontsize=9)
        # Right axis: score-level (residual head) saturation bound.
        ps = os.path.join(ROB, f"score_bound_{ds}_l1_gate.json")
        if os.path.exists(ps):
            s = json.load(open(ps))
            hd = s["head_dev_vs_L"]
            hks = sorted(int(k) for k in hd)
            hys = [hd[str(k)] for k in hks]
            ax2 = ax.twinx()
            ax2.plot(hks, hys, "^--", color="#31a354", lw=1.5, ms=4.5,
                     label=r"residual $|f(h')-f(h)|$")
            ax2.set_ylim(0, max(s["Delta_s_theory"], max(hys) * 1.25))
            ax2.set_ylabel("Residual deviation $|\\Delta'_t-\\Delta_t|$", fontsize=9,
                           color="#31a354")
            ax2.tick_params(axis="y", labelcolor="#31a354")
            h1, l1 = ax.get_legend_handles_labels()
            h2, l2 = ax2.get_legend_handles_labels()
            ax.legend(h1 + h2, l1 + l2, fontsize=6.5, loc="center right", framealpha=0.9)
        else:
            ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    p = os.path.join(PAPER, "theory_bound.pdf")
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    print("saved", p)


def fig_teachernoise():
    """Secondary: additive Gaussian teacher-noise robustness (UCF AUC)."""
    series = {
        "l1_gate": ("LDVN (learned $\\ell_1$ gate, ours)", "#e41a1c", "s-"),
        "l1cmp_linear": ("Matched linear (learned $\\ell_1$ gate)", "#377eb8", "o-"),
    }
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    for tag, (label, color, marker) in series.items():
        p = os.path.join(ROB, f"teachernoise_ucf_{tag}.json")
        if not os.path.exists(p):
            continue
        d = json.load(open(p))
        x = [r["level"] for r in d["levels"]]
        y = [r["auc"] for r in d["levels"]]
        ax.plot(x, y, marker, color=color, lw=2, ms=5, label=label)
    ax.set_xlabel("Teacher evidence noise $\\sigma$", fontsize=10)
    ax.set_ylabel("Frame-level AUC", fontsize=10)
    ax.set_ylim(0.75, 0.91)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="lower left")
    ax.set_title("Additive teacher-noise robustness (UCF)", fontsize=10)
    fig.tight_layout()
    p = os.path.join(PAPER, "robustness.pdf")
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    print("saved", p)


def fig_dynamics():
    """Dynamics-drift separation of clean vs corrupted evidence (learned-l1 gate)."""
    p = os.path.join(ROB, "dynamics_diag_ucf_l1_gate.json")
    if not os.path.exists(p):
        print("skip dynamics: no diagnostic")
        return
    d = json.load(open(p))["result"]
    labels = ["Clean\nevidence", "Corrupted\nevidence ($\\sigma=0.3$)"]
    vals = [d["rho_clean_anom_mean"], d["rho_noisy_anom_mean"]]
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    bars = ax.bar(labels, vals, color=["#377eb8", "#e41a1c"], width=0.55)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.3f}",
                ha="center", fontsize=10)
    ax.set_ylabel("Mean dynamics drift $\\rho$ (anomalous segments)", fontsize=9)
    ax.set_ylim(0.0, 0.55)
    ax.text(0.03, 0.90, f"KS = {d['ks_rho_clean_vs_noisy']:.3f},  p < 1e-12",
            transform=ax.transAxes, fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    p = os.path.join(PAPER, "tau_drift.pdf")
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    print("saved", p)


def fig_decay():
    """Deployment-realistic graded teacher-confidence decay (UCF AUC / XD AP)."""
    series = [
        ("l1cmp_linear",      "Linear + anchor",  "#377eb8", "o-"),
        ("l1cmp_lstm",        "LSTM + anchor",    "#ff7f00", "x-"),
        ("l1cmp_gru_bounded", "GRU (bounded state)", "#31a354", "v-"),
        ("l1cmp_transformer", "Transformer + anchor", "#984ea3", "d-"),
        ("l1_gate",           "LDVN (liquid)", "#e41a1c", "s-"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.5))
    for ax, ds, key, title, ylim in zip(
        axes, ("ucf", "xd"), ("auc", "ap"),
        ("UCF-Crime (frame AUC)", "XD-Violence (frame AP)"),
        ((0.50, 0.91), (0.32, 0.90))
    ):
        for tag, label, color, marker in series:
            dat = load_struct("decay", ds, tag, key)
            if dat is None:
                continue
            x, y = dat
            lw = 2.4 if tag == "l1_gate" else 1.4
            ax.plot(x, y, marker, color=color, lw=lw, ms=4.5, label=label)
        ax.set_xlabel("Teacher confidence decay $\\alpha$", fontsize=9)
        ax.set_ylabel("Frame-level " + ("AUC" if key == "auc" else "AP"), fontsize=9)
        ax.set_ylim(*ylim)
        ax.grid(alpha=0.3)
        ax.set_title(title, fontsize=10)
    axes[1].legend(fontsize=7.5, loc="lower left", framealpha=0.9)
    fig.tight_layout()
    p = os.path.join(PAPER, "decay.pdf")
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    print("saved", p)


def fig_design_rule():
    """Design prescription from the bound: tau_eff (via elapsed_time) controls
    short-gap bridging while long-gap deviation saturates, clean stays flat."""
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.5))
    for ax, ds, key, title in zip(
        axes, ("ucf", "xd"), ("auc", "ap"),
        ("UCF-Crime (frame AUC)", "XD-Violence (frame AP)")
    ):
        p = os.path.join(ROB, f"design_rule_{ds}_design_rule.json")
        if not os.path.exists(p):
            continue
        d = json.load(open(p))
        rows = d["rows"]
        tau = [r["tau_eff"] for r in rows]
        clean = [r["clean"][key] for r in rows]
        b2 = [r["by_blk"]["2"][key] for r in rows]
        b32 = [r["by_blk"]["32"][key] for r in rows]
        ax.plot(tau, b2, "o-", color="#e41a1c", lw=2.2, ms=5,
                label="short gap (blk=2)")
        ax.plot(tau, b32, "s-", color="#377eb8", lw=2.2, ms=5,
                label="long gap (blk=32)")
        ax.plot(tau, clean, "^--", color="#31a354", lw=1.6, ms=4.5,
                label="clean (0% blackout)")
        ax.set_xlabel("Effective memory horizon $\\tau_{\\mathrm{eff}}$ (segments)", fontsize=9)
        ax.set_ylabel("Frame-level " + ("AUC" if key == "auc" else "AP"), fontsize=9)
        ax.set_xlim(0.7, 11)
        ax.grid(alpha=0.3)
        ax.set_title(title, fontsize=10)
        ax.legend(fontsize=7.5, loc="center left", framealpha=0.9)
    fig.tight_layout()
    p = os.path.join(PAPER, "design_rule.pdf")
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    print("saved", p)


def fig_deployment_design():
    """Deployment-scale predict-then-verify: on real teacher-disagreement outage
    maps, the optimal integration horizon (tau_eff) tracks the data-driven real
    gap length L_gap, as prescribed by the bound."""
    from scipy.stats import spearmanr
    dts = [0.25, 0.5, 1.0, 2.0, 4.0]
    colors = ["#e41a1c", "#377eb8", "#31a354", "#984ea3", "#ff7f00"]
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.5))
    for ax, ds, key, title in zip(
        axes, ("ucf", "xd"), ("auc", "ap"),
        ("UCF-Crime (frame AUC)", "XD-Violence (frame AP)")
    ):
        p = os.path.join(ROB, f"deployment_design_{ds}_disagree_deployment.json")
        if not os.path.exists(p):
            continue
        d = json.load(open(p))
        tau = {float(k): v["tau_eff"] for k, v in d["tau_table"].items()}
        rows = d["results"]
        L = [r["L_gap_p75"] for r in rows]
        best_tau_all = [tau[r["dt_empirical_best"]] for r in rows]
        rho = spearmanr(L, best_tau_all).statistic
        # sort by L_gap for clean monotone curves
        order = np.argsort(L)
        Ls = [L[i] for i in order]
        for j, dt in enumerate(dts):
            y = [rows[i]["per_dt"][str(dt)]["metric"] for i in order]
            lw = 2.4 if dt == 0.25 else 1.3
            ls = "-" if dt == 0.25 else "--"
            ax.plot(Ls, y, ls, color=colors[j], lw=lw,
                    label=f"$\\Delta t={dt}$ ($\\tau={tau[dt]:.1f}$)")
        # empirical-best envelope
        ybest = [rows[i]["per_dt"][str(rows[i]["dt_empirical_best"])]["metric"]
                 for i in order]
        ax.plot(Ls, ybest, "ko-", lw=1.0, ms=4, mfc="none",
                label="empirical best")
        ax.set_xlabel("Real outage gap $L_{\\mathrm{gap}}$ (p75, segments)", fontsize=9)
        ax.set_ylabel("Frame-level " + ("AUC" if key == "auc" else "AP"), fontsize=9)
        ax.set_title(title + f"\n$\\rho_s(L_{{\\mathrm{{gap}}}},\\tau_{{\\mathrm{{eff}}}}^*)={rho:.2f}$",
                     fontsize=9.5)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=6.5, loc="lower left", framealpha=0.9, ncol=1)
    fig.tight_layout()
    p = os.path.join(PAPER, "deployment_design.pdf")
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    print("saved", p)


def fig_outage_map():
    """Real teacher-disagreement outage maps on two representative videos:
    the frozen teacher bank's probability curves and the label-free unreliable
    segments (max_{k>=1}|q_k - q_0| > eps), from which the data-driven gap scale
    L_gap = p75(run lengths) is derived."""
    fig, axes = plt.subplots(2, 1, figsize=(8.6, 4.2), sharex=False)
    ch_cols = ["#B64342", "#377eb8", "#31a354", "#984ea3"]
    ch_labs = ["DSANet anchor ($q_0$)", "aux 1", "aux 2", "aux 3"]
    for ax, ds, title in zip(axes, ("ucf", "xd"),
                             ("UCF-Crime (Burglary, $\\epsilon=0.20$)",
                              "XD-Violence ($\\epsilon=0.20$)")):
        p = os.path.join(ROB, f"outage_map_{ds}.json")
        if not os.path.exists(p):
            continue
        d = json.load(open(p))
        q = np.array(d["q"])
        if q.shape[1] != 4:
            q = q.T
        m = np.array(d["mask"])     # (T,)
        T = d["T"]
        assert q.shape == (T, 4), q.shape
        seg = np.arange(T)
        # shade unreliable segments
        ax.axvspan(-0.5, T - 0.5, color="none")
        for i in range(T):
            if m[i]:
                ax.axvspan(i - 0.5, i + 0.5, color="#e41a1c", alpha=0.13, lw=0)
        for k in range(4):
            ax.plot(seg, q[:, k], color=ch_cols[k], lw=2.0 if k == 0 else 1.0,
                    alpha=1.0 if k == 0 else 0.8, label=ch_labs[k] if ax is axes[0] else None)
        ax.axhline(0.5, color="#888888", ls=":", lw=0.9)
        ax.set_xlim(-1, T)
        ax.set_ylim(-0.02, 1.02)
        ax.set_ylabel("Teacher probability $q$", fontsize=8.5)
        ax.set_title(f"{title}  —  unreliable segments {100*d['outage_frac']:.0f}%, "
                     f"$L_{{\\mathrm{{gap}}}}$(p75)={d['L_gap_p75']:.1f}", fontsize=9)
        ax.grid(alpha=0.2)
    axes[1].set_xlabel("Segment index $t$", fontsize=9)
    import matplotlib.patches as mpatches
    h, l = axes[0].get_legend_handles_labels()
    h.append(mpatches.Patch(color="#e41a1c", alpha=0.22, label="unreliable (outage)"))
    l.append("unreliable (outage)")
    fig.legend(h, l, fontsize=7.6, loc="upper center", ncol=5, framealpha=0.9,
               bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    p = os.path.join(PAPER, "outage_map.pdf")
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    print("saved", p)


if __name__ == "__main__":
    fig_main_results()
    fig_theory_bound()
    fig_teachernoise()
    fig_dynamics()
    fig_decay()
    fig_design_rule()
    fig_deployment_design()
    fig_outage_map()
