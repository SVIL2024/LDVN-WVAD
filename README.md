# LDVN: Teacher-Anchored Liquid Networks with Bounded-State Robustness for Video Anomaly Detection

> Code repository: https://github.com/SVIL2024/LDVN-WVAD

Official implementation of **LDVN (Liquid Dynamics VAD Network)** for weakly
supervised video anomaly detection (WSVAD). LDVN pairs a conductance-based
liquid recurrent backbone (the official [`ncps`](https://github.com/mit-han-lab/ncps)
`LTCCell` + `AutoNCP`) with a learned $\ell_1$-sparse gate over a frozen
multi-teacher evidence bank and a zero-initialized residual anchor. The
convex-combination dynamics keep the hidden state within a reversal-potential
bound without clipping, yielding a contraction guarantee under missing teacher
evidence and a predictive design rule for the integration horizon.

## Requirements

```bash
pip install -r requirements.txt
```

Tested with PyTorch 2.x, Python 3.12, and `ncps` 0.2+. GPU is recommended but
not required.

## Data

LDVN uses the **official splits and 512-d CLIP features** of the VadCLIP
protocol for UCF-Crime and XD-Violence, plus frozen score streams from DSANet,
ReBA, and VadCLIP variants. This repository does not redistribute the datasets
or pretrained teacher scores; prepare them following the original releases
(VadCLIP, DSANet, ReBA) and place them under `--data` with the layout below.
All paths are configurable via CLI arguments in `src/config.py`.

```
data/
  features/    # 512-d CLIP segment features (.npy), keyed by video stem
  lists/       # ucf_CLIP_rgb.csv, ucf_CLIP_rgbtest.csv, gt_ucf.npy,
               # xd_CLIP_rgb.csv, xd_CLIP_rgbtest.csv, gt.npy
  teachers/    # frozen teacher score .npz files, e.g.
               # ucf_train_dsanet_full.npz, ucf_test_dsanet_full.npz,
               # ucf_train_reba_full.npz, ucf_test_reba_full.npz,
               # ucf_train_teacher_T4096_cbs15_N800.npz, ...
```

Point the loader at your local copies with `--feature-root`, `--list-root`, and
`--teacher-root` (defaults: `./data/features`, `./data/lists`, `./data/teachers`).

## Training

Default LDVN recipe (official `ncps` LTC+NCP cell, $K=4$ teacher bank, learned
$\ell_1$ gate $\lambda_g=0.03$, teacher-noise augmentation $\sigma=0.05$):

```bash
python -u src/train_ldvn_teacher.py \
  --dataset=ucf --teacher-source=multi --arch=ldvn \
  --T=128 --batch-size=32 --seed=234 \
  --lnn-cell=ltc --lnn-wiring=ncp --lnn-scales=1 --backbone-units=128 \
  --hidden=64 --teacher-gate --gate-init=-2.0 --gate-l1=0.03 \
  --teacher-noise-train=0.05 --train-view-mode=avg \
  --frame-lambda=0.1 --video-lambda=1.0 --epochs=15 \
  --lr=0.001 --weight-decay=0.0001 --out-dir=./results --tag=ldvn_ucf
```

For XD-Violence, change `--dataset=xd` (and `--tag=ldvn_xd`). See
`examples/run_ldvn.sh` for a ready-to-run script.

## Evaluation

Same-protocol backbone comparison (linear / GRU / LSTM / GRU-bounded / Transformer /
LTC+NCP), structured teacher corruptions (blackout, decay, burst, shift),
bounded-state bound verification, design-prescription sweep, and deployment
predict-then-verify are all driven by the scripts in `src/`:

```bash
# Backbone comparison harness
python -u src/train_unified.py --dataset=ucf --teacher-source=multi --backbone=ltc_ncp

# Structured teacher-evidence corruption
python -u src/structural_robust_eval.py --checkpoint=<ckpt.pth> --dataset=ucf

# Contraction/design verification and deployment validation
python -u src/ltc_bound_verify.py --checkpoint=<ckpt.pth> --dataset=ucf
python -u src/design_rule_eval.py --checkpoint=<ckpt.pth> --dataset=ucf
python -u src/deployment_design_eval.py --checkpoint=<ckpt.pth> --dataset=ucf --criterion=disagree
```

Every script documents its arguments via `--help`; all defaults are declared in
`src/config.py`.

## Repository structure

```
src/       # training, models, data loaders, evaluation drivers
paper/     # manuscript PDF and figure-generation scripts
examples/  # example run commands
```

## Citation

If you use this code, please cite the associated paper:

```bibtex
@article{ldvn2026,
  title={LDVN: Teacher-Anchored Liquid Networks with Bounded-State Robustness for Video Anomaly Detection},
  author={LDVN Authors},
  year={2026}
}
```

## License

MIT — see `LICENSE`.
