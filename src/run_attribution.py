"""Additive component-attribution ablation for XD/UCF gain decomposition.

All rungs run in the SAME unified harness (train_unified.py), same seed 234,
same T=128, hidden=64, frame-lambda=0.1, epochs=8, early-stop-patience=2, and
official-test-set AUC/AP selection (the WSVAD field standard). Each rung adds
exactly one component over the previous one, isolating its marginal effect:

  R0  anchor + linear residual, single DSANet teacher, no noise aug
  R1  R0 + teacher-noise augmentation (sigma=0.05 in training)
  R2  R1 + K=4 multi-teacher bank and learned l1 gate (lambda_g=0.03)
  R3  R2 + liquid backbone (official ncps LTC+NCP) replacing linear

R2 reproduces Table~I Linear; R3 reproduces the LDVN backbone effect. The
difference R3 - R2 is the pure contribution of the liquid temporal operator.
Resumable: skips a job if its expected JSON already exists.
"""
import os
import time
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = r"C:\Program Files\Python312\python"
MASTER = os.path.join(ROOT, "results", "_attribution_master.log")
WORKERS = 2

BASE = ["--T", "128", "--hidden", "64", "--frame-lambda", "0.1",
        "--epochs", "8", "--early-stop-patience", "2", "--save-threshold", "0.70",
        "--seed", "234"]

JOBS = []
for ds in ("ucf", "xd"):
    out_dir = os.path.join(ROOT, "results", ds, "unified", "attribution")
    os.makedirs(out_dir, exist_ok=True)
    # R0: single DSANet anchor + linear residual, no noise aug, no gate
    JOBS.append((f"R0_{ds}", "src/train_unified.py",
                 ["--dataset", ds, "--tag", "attr_r0", "--backbone", "linear",
                  "--gate-mode", "none", "--teacher-source", "dsanet",
                  "--teacher-noise-train", "0.0"] + BASE,
                 os.path.join(out_dir, f"{ds}_attr_r0.json")))
    # R1: + teacher-noise augmentation sigma=0.05
    JOBS.append((f"R1_{ds}", "src/train_unified.py",
                 ["--dataset", ds, "--tag", "attr_r1", "--backbone", "linear",
                  "--gate-mode", "none", "--teacher-source", "dsanet",
                  "--teacher-noise-train", "0.05"] + BASE,
                 os.path.join(out_dir, f"{ds}_attr_r1.json")))
    # R2: + K=4 multi-teacher bank + learned l1 gate (== Table I Linear)
    JOBS.append((f"R2_{ds}", "src/train_unified.py",
                 ["--dataset", ds, "--tag", "attr_r2", "--backbone", "linear",
                  "--gate-mode", "learned", "--teacher-source", "multi",
                  "--teacher-gate", "--gate-l1", "0.03", "--teacher-noise-train", "0.05"] + BASE,
                 os.path.join(out_dir, f"{ds}_attr_r2.json")))
    # R3: + liquid backbone (== LDVN operator)
    JOBS.append((f"R3_{ds}", "src/train_unified.py",
                 ["--dataset", ds, "--tag", "attr_r3", "--backbone", "ltc_ncp",
                  "--gate-mode", "learned", "--teacher-source", "multi",
                  "--teacher-gate", "--gate-l1", "0.03", "--teacher-noise-train", "0.05"] + BASE,
                 os.path.join(out_dir, f"{ds}_attr_r3.json")))


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(MASTER, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def run(job):
    name, script, args, out = job
    if os.path.exists(out):
        return name, "SKIP", ""
    cmd = [PY, "-u", script] + args
    t0 = time.time()
    p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    dt = time.time() - t0
    tail = "\n".join((p.stdout or "").splitlines()[-4:])
    if p.returncode != 0:
        tail += "\nSTDERR: " + "\n".join((p.stderr or "").splitlines()[-8:])
    else:
        d = json.load(open(out, encoding="utf-8"))
        tail += f"\n=> AUC={d['best_auc']:.4f} AP={d['best_ap']:.4f} e{d['best_epoch']}"
    return name, f"rc={p.returncode} {dt:.0f}s", tail


def main():
    log("START attribution ablation")
    todo = [j for j in JOBS if not os.path.exists(j[3])]
    log(f"{len(todo)} to run / {len(JOBS)} total")
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        futs = {ex.submit(run, j): j for j in todo}
        for fut in as_completed(futs):
            name, status, tail = fut.result()
            log(f"{name}: {status}\n    " + tail.replace("\n", "\n    "))
    log("DONE attribution ablation")


if __name__ == "__main__":
    main()
