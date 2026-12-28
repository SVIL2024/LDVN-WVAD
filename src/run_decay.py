"""Deployment-realistic graded teacher-confidence decay evaluation.

Runs structural_robust_eval.py --corrupt decay on the main tn005 checkpoints
(LDVN + 4 comparison backbones) on both datasets, producing a smooth reliability
degradation curve from clean (level=0) to fully uninformative teacher (level=1).
Resumable: skips a job if its expected JSON already exists.
"""
import os
import time
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = r"C:\Program Files\Python312\python"
MASTER = os.path.join(ROOT, "results", "_decay_master.log")
WORKERS = 2
LEVELS = "0.0,0.2,0.4,0.6,0.8,1.0"

JOBS = []
for ds in ("ucf", "xd"):
    ldvn = json.load(open(os.path.join(ROOT, "results", ds, f"{ds}_ldvn_ta_unified_l1_tn005.json")))["best_path"]
    ck = {"ldvn": (ldvn, "l1_gate")}
    for role in ("linear", "gru", "gru_bounded", "transformer"):
        p = json.load(open(os.path.join(ROOT, "results", ds, "unified",
                                        f"{ds}_l1cmp_fair_tn005_{role}.json")))["best_path"]
        ck[role] = (p, f"l1cmp_{role}")
    for role, (path, tag) in ck.items():
        out = os.path.join(ROOT, "results", "robust", f"struct_decay_{ds}_{tag}.json")
        JOBS.append((f"decay_{ds}_{role}", path, tag, ds, out))


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(MASTER, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def run(job):
    name, path, tag, ds, out = job
    if os.path.exists(out):
        return name, "SKIP", ""
    cmd = [PY, "-u", "src/structural_robust_eval.py", "--checkpoint", path,
           "--tag", tag, "--dataset", ds, "--corrupt", "decay", "--levels", LEVELS]
    t0 = time.time()
    p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    dt = time.time() - t0
    tail = "\n".join((p.stdout or "").splitlines()[-4:])
    if p.returncode != 0:
        tail += "\nSTDERR: " + "\n".join((p.stderr or "").splitlines()[-6:])
    return name, f"rc={p.returncode} {dt:.0f}s", tail


def main():
    log("START decay robustness")
    todo = [j for j in JOBS if not os.path.exists(j[4])]
    log(f"{len(todo)} to run / {len(JOBS)} total")
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        futs = {ex.submit(run, j): j for j in todo}
        for fut in as_completed(futs):
            name, status, tail = fut.result()
            log(f"{name}: {status}\n    " + tail.replace("\n", "\n    "))
    log("DONE decay robustness")


if __name__ == "__main__":
    main()
