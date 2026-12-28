"""Regenerate all LDVN results under the uniform teacher-noise augmentation recipe.

Every model (LDVN, linear, GRU, Transformer, and gate-l1 ablations) is trained with
--teacher-noise-train 0.05; all downstream eval JSONs are then recomputed on the
exact resulting checkpoints so every number in the paper shares one provenance.
Resumable: skips a job if its expected output JSON already exists.
"""
import os
import sys
import json
import time
import glob
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = r"C:\Program Files\Python312\python"
MASTER = os.path.join(ROOT, "results", "_regen_tn005_master.log")
WORKERS = 2

def common(gate_l1="0.03"):
    return ["--teacher-source", "multi", "--teacher-gate", "--gate-l1", gate_l1,
            "--T", "128", "--hidden", "64", "--frame-lambda", "0.1",
            "--forecast-lambda", "0.0", "--teacher-noise-train", "0.05"]

TRAIN = []
EVAL = []


def add_train(name, script, args, out_json):
    TRAIN.append({"name": name, "script": script, "args": args, "out": out_json})


def add_eval(name, args, out_json):
    EVAL.append({"name": name, "script": args[0], "args": args[1:], "out": out_json})


# ---------------- Training ----------------
for ds in ("ucf", "xd"):
    # LDVN main seeds
    for seed in (234, 999999, 789):
        tag = "ta_unified_l1_tn005" if seed == 234 else f"ta_unified_l1_tn005_s{seed}"
        out = os.path.join(ROOT, "results", ds, f"{ds}_ldvn_{tag}.json")
        add_train(f"ldvn_{ds}_s{seed}", "src/train_ldvn_teacher.py",
                  ["--dataset", ds, "--arch", "ldvn", "--tag", tag] + common() +
                  ["--lnn-cell", "ltc", "--lnn-wiring", "ncp",
                   "--epochs", "15", "--early-stop-patience", "4",
                   "--save-threshold", "0.70", "--seed", str(seed)], out)
    # Gate-l1 ablations (lambda_g = 0, 0.01, 0.02; 0.03 is main)
    for gl, suf in (("0.0", "gl0"), ("0.01", "gl001"), ("0.02", "gl002")):
        tag = f"ta_unified_l1_tn005_{suf}"
        out = os.path.join(ROOT, "results", ds, f"{ds}_ldvn_{tag}.json")
        add_train(f"abl_{ds}_{suf}", "src/train_ldvn_teacher.py",
                  ["--dataset", ds, "--arch", "ldvn", "--tag", tag] + common(gl) +
                  ["--lnn-cell", "ltc", "--lnn-wiring", "ncp",
                   "--epochs", "15", "--early-stop-patience", "4",
                   "--save-threshold", "0.70", "--seed", "234"], out)
    # Comparison backbones (learned l1 gate, same recipe)
    for bb in ("linear", "gru", "transformer"):
        tag = "l1cmp_fair_tn005"
        out = os.path.join(ROOT, "results", ds, "unified", f"{ds}_{tag}_{bb}.json")
        add_train(f"cmp_{ds}_{bb}", "src/train_unified.py",
                  ["--dataset", ds, "--backbone", bb, "--gate-mode", "learned",
                   "--tag", tag] + common() +
                  ["--epochs", "8", "--early-stop-patience", "2",
                   "--save-threshold", "0.70", "--seed", "234"], out)

# ---------------- Evals (built after training from ckpt manifest) ----------------
def build_evals(ck):
    """ck[(dataset, role)] = checkpoint path. role in ldvn/linear/gru/transformer."""
    def c(ds, role):
        return ck[(ds, role)]

    # Structural blackout (0..0.6) for all 4 backbones on both datasets
    for ds in ("ucf", "xd"):
        for role, tag in (("ldvn", "l1_gate"), ("linear", "l1cmp_linear"),
                          ("gru", "l1cmp_gru"), ("transformer", "l1cmp_transformer")):
            out = os.path.join(ROOT, "results", "robust",
                               f"struct_blackout_{ds}_{tag}.json")
            add_eval(f"blackout_{ds}_{role}",
                     ["src/structural_robust_eval.py", "--checkpoint", c(ds, role),
                      "--tag", tag, "--dataset", ds, "--corrupt", "blackout",
                      "--levels", "0.0,0.1,0.2,0.3,0.4,0.5,0.6"], out)
    # Burst / shift (UCF) for ldvn, linear, transformer
    for corrupt in ("burst", "shift"):
        for role, tag in (("ldvn", "l1_gate"), ("linear", "l1cmp_linear"),
                          ("transformer", "l1cmp_transformer")):
            out = os.path.join(ROOT, "results", "robust",
                               f"struct_{corrupt}_ucf_{tag}.json")
            add_eval(f"{corrupt}_ucf_{role}",
                     ["src/structural_robust_eval.py", "--checkpoint", c("ucf", role),
                      "--tag", tag, "--dataset", "ucf", "--corrupt", corrupt,
                      "--levels", "0.0,0.6"], out)
    # Additive teacher-noise robustness (UCF) for ldvn + linear
    for role, tag in (("ldvn", "l1_gate"), ("linear", "l1cmp_linear")):
        out = os.path.join(ROOT, "results", "robust",
                           f"teachernoise_ucf_{tag}.json")
        add_eval(f"teachernoise_ucf_{role}",
                 ["src/robust_eval_ldvn.py", "--checkpoint", c("ucf", role),
                  "--tag", tag, "--dataset", "ucf",
                  "--levels", "0.0,0.1,0.2,0.3,0.4,0.5"], out)
    # Theory bound (UCF + XD) on LDVN
    for ds in ("ucf", "xd"):
        out = os.path.join(ROOT, "results", "robust", f"ltc_bound_{ds}_l1_gate.json")
        add_eval(f"bound_{ds}",
                 ["src/ltc_bound_verify.py", "--checkpoint", c(ds, "ldvn"),
                  "--dataset", ds, "--tag", "l1_gate"], out)
    # Dynamics diagnostic (UCF) on LDVN
    out = os.path.join(ROOT, "results", "robust", "dynamics_diag_ucf_l1_gate.json")
    add_eval("dynamics_ucf",
             ["src/ldvn_tau_diag.py", "--checkpoint", c("ucf", "ldvn"),
              "--tag", "l1_gate", "--dataset", "ucf", "--noise", "0.3"], out)
    # Cross-teacher generalization (LDVN + linear, UCF + XD)
    for ds in ("ucf", "xd"):
        for role in ("ldvn", "linear"):
            stem = os.path.basename(c(ds, role)).replace(".pth", "")
            if len(stem) > 60:
                stem = f"ldvn_l1_{ds}_s234"
            out = os.path.join(ROOT, "results", ds, "unified",
                               f"cross_teacher_{stem}.json")
            add_eval(f"crossteacher_{ds}_{role}",
                     ["src/cross_teacher_eval.py", "--ckpt", c(ds, role)], out)


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(MASTER, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def run_job(job):
    if os.path.exists(job["out"]):
        return job["name"], "SKIP", ""
    cmd = [PY, "-u", job["script"]] + job["args"]
    t0 = time.time()
    p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    dt = time.time() - t0
    tail = "\n".join((p.stdout or "").splitlines()[-3:])
    if p.returncode != 0:
        tail += "\nSTDERR: " + "\n".join((p.stderr or "").splitlines()[-6:])
    return job["name"], f"rc={p.returncode} {dt:.0f}s", tail


def pool(jobs, label):
    todo = [j for j in jobs if not os.path.exists(j["out"])]
    log(f"=== {label}: {len(todo)} to run / {len(jobs)} total ===")
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        futs = {ex.submit(run_job, j): j for j in todo}
        for fut in as_completed(futs):
            name, status, tail = fut.result()
            log(f"{label} {name}: {status}")
            if tail:
                with open(MASTER, "a", encoding="utf-8") as f:
                    for ln in tail.splitlines():
                        f.write("    " + ln + "\n")
    done = sum(1 for j in jobs if os.path.exists(j["out"]))
    log(f"=== {label}: {done}/{len(jobs)} outputs present ===")


def ckpt_from_json(path, role):
    d = json.load(open(path, encoding="utf-8"))
    p = d.get("best_path")
    if not p or not os.path.exists(p):
        raise RuntimeError(f"checkpoint missing for {role} in {path}: {p}")
    return p


def main():
    log("START regen_tn005")
    pool(TRAIN, "TRAIN")
    # Build checkpoint manifest
    ck = {}
    for ds in ("ucf", "xd"):
        ck[(ds, "ldvn")] = ckpt_from_json(
            os.path.join(ROOT, "results", ds, f"{ds}_ldvn_ta_unified_l1_tn005.json"), "ldvn")
        for role in ("linear", "gru", "transformer"):
            ck[(ds, role)] = ckpt_from_json(
                os.path.join(ROOT, "results", ds, "unified",
                             f"{ds}_l1cmp_fair_tn005_{role}.json"), role)
    build_evals(ck)
    pool(EVAL, "EVAL")
    log("DONE regen_tn005")


if __name__ == "__main__":
    main()
