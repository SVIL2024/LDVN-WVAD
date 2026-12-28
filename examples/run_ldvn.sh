#!/usr/bin/env bash
# Reproduce the default LDVN recipe on UCF-Crime and XD-Violence.
# Adjust --feature-root / --list-root / --teacher-root in src/config.py (or pass
# them explicitly) to point to your local copy of the official VadCLIP features,
# split lists, and frozen teacher scores.
set -euo pipefail

COMMON="--teacher-source=multi --arch=ldvn --T=128 --batch-size=32 --seed=234 \
  --lnn-cell=ltc --lnn-wiring=ncp --lnn-scales=1 --backbone-units=128 \
  --hidden=64 --teacher-gate --gate-init=-2.0 --gate-l1=0.03 \
  --teacher-noise-train=0.05 --train-view-mode=avg \
  --frame-lambda=0.1 --video-lambda=1.0 --epochs=15 \
  --lr=0.001 --weight-decay=0.0001 --out-dir=./results"

python -u src/train_ldvn_teacher.py --dataset=ucf $COMMON --tag=ldvn_ucf
python -u src/train_ldvn_teacher.py --dataset=xd  $COMMON --tag=ldvn_xd
