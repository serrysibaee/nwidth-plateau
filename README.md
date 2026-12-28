# nwidth-plateau

Experiment code for the proposal *Why wider PDE surrogates stop improving: a Kolmogorov-width theory of the width plateau*.

## Setup

```bash
pip install -r requirements.txt
export NW_ROOT=/data/nwidth        # data, runs, predictions and logs all go here
```

Run everything from this folder. PDEBench files go in `$NW_ROOT/pdebench/`.

## Workflow

```bash
python scripts/predict.py --sweep configs/sweeps/minimum.yaml --tag minimum --evidence <file>   # 1. freeze predictions first
python scripts/predict.py --verify predictions/predictions_2026-12-28_minimum.json              #    same data here?
python scripts/sweep.py configs/sweeps/minimum.yaml > manifest.txt   # 2. one resolved config per run
python scripts/sweep.py configs/sweeps/minimum.yaml --dry-run    #    run count and GPU-hours
bash scripts/launch.sh manifest.txt --gpus 0-7 --per-gpu 4       # 3. run on the server
python scripts/summarize.py minimum --predictions predictions/predictions_2026-12-28_minimum.json   # 4. table + P2 check
```

A single run: `python -m nwidth.train --config X --seed S [--set model.width=64]`.

Sweeps: `smoke` (32 runs, about a minute on a laptop CPU), `p2_laptop` (the same 32 runs at 2,000 steps, for the laptop P2 comparison), `minimum` (1,320 runs, at most about 102 GPU-hours; run it first), `core` (3,660 runs, at most about 384 GPU-hours). Set the width of the depth blocks to the measured plateau width before running them. Summaries count only the runs in the sweep's current YAML; runs left over from an older version are left out.

## Layout

```
configs/            defaults.yaml, tasks/, models/, sweeps/
data/generate.py    heat1d and step_adv1d generators (exact solutions, seeded)
data/pdebench.py    PDEBench HDF5 loaders (not yet checked against the real files)
nwidth/svd.py       snapshot SVD, rank-r surrogate curves e_proj and e_reg, r*(D)
scripts/baseline_check.py  laptop evidence for a baseline change (with the exact-feature check on heat)
nwidth/models/      pcanet, deeponet, fno, transformer, nomad
nwidth/param.py     SP and muP / Depth-muP optimizer groups
nwidth/train.py     one run = one config + seed
nwidth/diagnostics.py  effective rank, plateau fits, autoencoder sweep
scripts/            predict.py, sweep.py, launch.sh, summarize.py, baseline_check.py
tests/              python -m pytest (about 50 s on CPU)
predictions/        copies of frozen predictions files (the originals are in $NW_ROOT/predictions/)
```

## Run folder

`$NW_ROOT/runs/<sweep>/<run id>/` holds `config.yaml`, `meta.json` (git commit, FLOPs per step), `metrics.csv`, `final.json`, `model.pt` and `DONE`. A finished run skips itself. A killed run resumes from `ckpt.pt` and reaches the same result as an uninterrupted one (this is tested).

## Status

- Tested on CPU: generators against exact solutions, SVD curves, all five models in 1D and 2D, muP roles, training, resume, skip, sweep expansion, predictions, launcher.
- Not yet tested: the CUDA path (bf16 autocast, torch.compile), the PDEBench loaders (no files yet), muP coordinate checks, Depth-muP.
- r*(D), decided on 2026-12-23: the proposal's `argmin_r e_CV(r, D)` always returns the full rank, because the bases are nested. r*(D) is now the smallest rank within 2% (frozen; 1% and 5% only as a sensitivity check) of the minimum validation error of a rank-r surrogate: POD basis of the D training cases, coefficients predicted by one regressor (k-NN, ridge, ridge with products or an MLP, picked once per task and D on an inner split), then reconstructed. See the docstring of `nwidth/svd.py`.
- Baseline change, 2026-12-28 (see `BASELINE_CHANGE` in `scripts/predict.py`): ridge with products (input features times the scalar input, κ or the speed, to the powers 1–3) added as a fourth candidate, because FNO beat the old baseline by 12–13x on heat in the laptop rerun. With it the heat control holds on the laptop data; an exact-feature check shows linear reconstruction was not the limit. PCA-Net is in the width blocks. The frozen minimum predictions are `predictions/predictions_2026-12-28_minimum.json`.
- P2, restated on 2026-12-23 (see `P2_RESTATED` in `scripts/predict.py`): claimed for linear-decoder models (DeepONet, PCA-Net); heat1d is the control; on step advection an FNO or transformer beating the baseline by more than 2x is read as nonlinear reconstruction (Lanthaler et al., ICLR 2023).
