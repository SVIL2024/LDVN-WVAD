"""Deployment-scale predict-then-verify validation of the design prescription.

Unlike the synthetic blackout sweep (design_rule_eval.py, which injects uniform
contiguous blocks of chosen length), this script builds the teacher-evidence
degradation FROM REAL FROZEN TEACHER OUTPUTS, and tests the prescription as a
genuine a-priori design decision:

  1. Real outage map: a segment is treated as having unreliable / missing
     teacher evidence when the real anchor (DSANet) probability is near 0.5,
     |q_0 - 0.5| < eps. Such segments are replaced by q=0.5 (the anchor's own
     logit is already ~0, i.e. the detector itself provides no evidence). No
     corruption is injected at random; the spatial pattern is the detector's
     real uncertainty map. Two real criteria are supported:
       - 'low_conf': |q_0 - 0.5| < eps (detector self-uncertainty)
       - 'disagree' : max_k |q_k - q_0| > eps on auxiliary teachers (evidence
                      conflict across the real teacher bank)
  2. Real gap scale L_gap: measured as the 75th percentile of contiguous
     unreliable-run lengths on this deployment's real outage map (data-driven,
     not a chosen block length).
  3. A-PRIORI prescription: choose the LARGEST elapsed_time dt* whose
     tau_eff(dt*) >= L_gap (the tightest contraction ceiling Delta_e/(1-rho)
     that still retains reliable-neighbor evidence across the real gap), using
     ONLY the analytic tau_eff(dt) relation from the bound, WITHOUT looking at
     any test performance. If no dt covers L_gap, take the smallest dt
     (longest available memory horizon).
  4. Verify: compare dt* against all dt on the real degraded stream, reporting
     exact hit, one-step proximity, regret, and whether prescription-feasible
     dt dominate prescription-violating dt, across eps levels and both datasets.

This upgrades the theory from post-hoc explanation to a predictive design tool
validated on real, unseen teacher-uncertainty patterns.
"""
import os
import sys
import json
import argparse

import numpy as np
import torch
from sklearn.metrics import roc_auc_score, average_precision_score
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as cfgmod
from data import TestDataset, test_collate
from robust_eval_ldvn import build_model
from ltc_bound_verify import cell_step_stats, model_step, softplus


def run_lengths(mask):
    d = np.diff(np.concatenate(([0], mask.astype(int), [0])))
    s = np.where(d == 1)[0]
    e = np.where(d == -1)[0]
    return (e - s) if len(s) else np.array([], dtype=int)


def real_outage_mask(t, criterion, eps):
    """t: (T,K) real teacher probs, channel 0 = anchor. Returns bool (T,)."""
    q0 = t[:, 0]
    if criterion == "low_conf":
        return np.abs(q0 - 0.5) < eps
    elif criterion == "disagree":
        return (np.abs(t[:, 1:] - q0[:, None]).max(axis=1) > eps)
    else:
        raise ValueError(criterion)


def measure_tau(model, loader, device, dt, max_videos=10):
    """Measure rho95 / tau_eff on clean trajectories for a given elapsed_time."""
    cell = model.dyn.cells[0]
    model.dyn.elapsed[0] = dt
    ct = softplus(cell._params["cm"]).new_full(
        (cell.state_size,), cell._ode_unfolds / dt)
    al = []
    n = 0
    with torch.no_grad():
        for xs, ts, _ in loader:
            if n >= max_videos:
                break
            n += 1
            x = xs[0].to(device); t = ts[0].to(device)
            v = torch.zeros(1, cell.state_size, device=device)
            for i in range(x.shape[0]):
                z, _ = model_step(model, x[i:i + 1], t[i:i + 1])
                v, a, _ = cell_step_stats(cell, z, v, ct)
                al.append(a.cpu().numpy())
    a = np.concatenate(al)
    rho95 = float(np.percentile(a, 95))
    return rho95, float(-1.0 / np.log(min(rho95, 0.9999)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--dataset", default="ucf")
    p.add_argument("--tag", default="deployment")
    p.add_argument("--criterion", choices=["low_conf", "disagree"], default="low_conf")
    p.add_argument("--eps", default="0.05,0.10,0.15,0.20,0.25,0.30,0.40")
    p.add_argument("--elapsed", default="0.25,0.5,1.0,2.0,4.0")
    p.add_argument("--max-videos", type=int, default=9999)
    p.add_argument("--batch-chunk", type=int, default=32)
    p.add_argument("--seed", type=int, default=3141)
    p.add_argument("--device", default=None)
    ap = p.parse_args()

    device = torch.device(ap.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    state = torch.load(ap.checkpoint, map_location="cpu", weights_only=False)
    model, cfg = build_model(state, device)
    cfg["dataset"] = ap.dataset
    model.eval()
    ds = TestDataset(cfg, seed=int(cfg["seed"]) + 1000)
    loader = DataLoader(ds, batch_size=1, shuffle=False, collate_fn=test_collate)
    items = [(xs[0], ts[0]) for xs, ts, _ in loader][:ap.max_videos]
    gt = ds.meta["gt"]
    metric = "auc" if ap.dataset == "ucf" else "ap"
    elapsed_list = [float(x) for x in ap.elapsed.split(",")]
    eps_list = [float(x) for x in ap.eps.split(",")]
    out_dir = os.path.join(cfgmod.parser.get_default("out_dir"), "robust")

    # 1) Analytic tau_eff(dt) from the bound (no test labels involved).
    #    Reuse the exact table from design_rule_eval.py when available so the
    #    deployment prescription is anchored to the same cell as Table~tab:design.
    tau_path = os.path.join(out_dir, f"design_rule_{ap.dataset}_design_rule.json")
    if os.path.exists(tau_path):
        dr = json.load(open(tau_path, encoding="utf-8"))
        tau_table = {float(r["elapsed"]): {"rho95": r["rho95"], "tau_eff": r["tau_eff"]}
                     for r in dr["rows"]}
        tau_table = {dt: tau_table[dt] for dt in elapsed_list}
    else:
        tau_table = {}
        for dt in elapsed_list:
            rho, tau = measure_tau(model, loader, device, dt)
            tau_table[dt] = {"rho95": rho, "tau_eff": tau}
    print("[tau table]", {dt: round(tau_table[dt]["tau_eff"], 2) for dt in elapsed_list}, flush=True)

    def score(arr):
        n = min(len(arr), len(gt))
        return (float(roc_auc_score(gt[:n], arr[:n])),
                float(average_precision_score(gt[:n], arr[:n])))

    # 2) Build REAL outage maps and corrupt teacher streams for each eps.
    #    Precompute (x, tb) pairs per eps; then batch across videos for each dt.
    eps_data = {}
    for eps in eps_list:
        masks = []
        all_runs = []
        for x, t in items:
            m = real_outage_mask(t.numpy(), ap.criterion, eps)
            masks.append(m)
            all_runs.extend(run_lengths(m).tolist())
        frac = float(np.mean([m.mean() for m in masks]))
        L_gap = float(np.percentile(all_runs, 75)) if all_runs else 0.0
        # 3) A-PRIORI prescription: tightest dt (largest dt) with tau_eff >= L_gap
        feasible = [dt for dt in elapsed_list if tau_table[dt]["tau_eff"] >= L_gap]
        dt_star = max(feasible) if feasible else min(elapsed_list)
        corrupt = []
        for (x, t), m in zip(items, masks):
            tb = t.clone()
            tb[m, :] = 0.5
            corrupt.append((x, tb))
        eps_data[eps] = {"frac": frac, "L_gap": L_gap, "dt_star": dt_star,
                         "feasible": feasible, "corrupt": corrupt}

    # 4) Evaluate all (eps, dt) with length-bucketed batched forward passes.
    #    Sorting by sequence length avoids padding short videos to rare very
    #    long ones (T up to 6750); restore original video order before scoring.
    all_Ts = [c[0].shape[0] for c in eps_data[eps_list[0]]["corrupt"]]
    order = np.argsort(all_Ts)
    inv_order = np.empty_like(order)
    inv_order[order] = np.arange(len(order))
    per_dt_all = {eps: {dt: None for dt in elapsed_list} for eps in eps_list}
    for dt in elapsed_list:
        model.dyn.elapsed[0] = dt
        for eps in eps_list:
            corrupt = eps_data[eps]["corrupt"]
            scores = [None] * len(corrupt)
            with torch.no_grad():
                for s in range(0, len(order), ap.batch_chunk):
                    idx = order[s:s + ap.batch_chunk]
                    chunk = [corrupt[i] for i in idx]
                    Ts = [c[0].shape[0] for c in chunk]
                    Tmax = max(Ts)
                    xb = torch.stack([torch.cat([c[0], c[0].new_zeros(Tmax - c[0].shape[0], 512)])
                                      for c in chunk]).to(device)
                    tb = torch.stack([torch.cat([c[1], c[1].new_full((Tmax - c[1].shape[0], c[1].shape[1]), 0.5)])
                                      for c in chunk]).to(device)
                    _, diag = model(xb, teacher=tb)
                    probs = torch.sigmoid(diag["logits"]).cpu().numpy()  # (B,Tmax)
                    for j, (oi, Tj) in enumerate(zip(idx, Ts)):
                        scores[oi] = np.repeat(probs[j, :Tj], 16)
            a, ap_v = score(np.concatenate(scores))
            per_dt_all[eps][dt] = {"auc": a, "ap": ap_v,
                                   "metric": a if metric == "auc" else ap_v}
        print(f"[dt={dt:.2f}] done", flush=True)

    results = []
    for eps in eps_list:
        ed = eps_data[eps]
        dt_star = ed["dt_star"]
        L_gap = ed["L_gap"]
        per_dt = {}
        for dt in elapsed_list:
            rec = dict(per_dt_all[eps][dt])
            rec["prescribed"] = (dt == dt_star)
            rec["feasible"] = tau_table[dt]["tau_eff"] >= L_gap
            per_dt[dt] = rec
        vals = {dt: per_dt[dt]["metric"] for dt in elapsed_list}
        best_dt = max(vals, key=vals.get)
        feasible_vals = [vals[dt] for dt in ed["feasible"]]
        infeasible_vals = [vals[dt] for dt in elapsed_list if dt not in ed["feasible"]]
        entry = {
            "eps": eps, "outage_frac": ed["frac"], "L_gap_p75": L_gap,
            "dt_prescribed": dt_star, "dt_empirical_best": best_dt,
            "hit": (dt_star == best_dt),
            "one_step": (abs(elapsed_list.index(dt_star) - elapsed_list.index(best_dt)) <= 1),
            "regret": vals[best_dt] - vals[dt_star],
            "feasible_minus_infeasible": (
                (float(np.mean(feasible_vals)) - float(np.mean(infeasible_vals)))
                if feasible_vals and infeasible_vals else None),
            "per_dt": per_dt,
        }
        results.append(entry)
        print(f"[eps={eps:.2f}] outage={ed['frac']:.3f} L_gap(p75)={L_gap:.1f} "
              f"dt*={dt_star} best={best_dt} hit={entry['hit']} "
              f"regret={entry['regret']:.4f} "
              + " ".join(f"{dt}:{vals[dt]:.4f}" for dt in elapsed_list), flush=True)

    out = {"checkpoint": os.path.basename(ap.checkpoint), "dataset": ap.dataset,
           "tag": ap.tag, "criterion": ap.criterion, "metric": metric,
           "n_videos": len(items), "tau_table": tau_table, "results": results}
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"deployment_design_{ap.dataset}_{ap.criterion}_{ap.tag}.json")
    json.dump(out, open(path, "w", encoding="utf-8"), indent=1)
    hits = sum(r["hit"] for r in results)
    near = sum(r["one_step"] for r in results)
    print(f"[SUMMARY] hit={hits}/{len(results)} within_one_step={near}/{len(results)} "
          f"mean_regret={np.mean([r['regret'] for r in results]):.5f}", flush=True)
    print("[Saved]", path)


if __name__ == "__main__":
    main()
