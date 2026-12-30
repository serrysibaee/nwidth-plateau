# nwidth-plateau: technical summary

This is the code for the proposal "Why wider PDE surrogates stop improving". It describes the code as of 30 December 2026.

**Scope:** everything here is the full-size setup that runs on the server, except the last section, "Small test". "Server run" lists exactly what the server runs and what it needs.

## Environment
- **Code:** about 3,090 lines of Python and a 78-line launch script. There are 61 tests, and all of them pass on CPU and on an A100 (2 need a GPU).
- **Software:** Python 3.13, PyTorch 2.16 (CPU build on the laptop), NumPy 2.5, PyYAML, h5py and pytest (`requirements.txt`).
- **Laptop environment:** `%USERPROFILE%\.venvs\nwidth`. It is outside OneDrive so it is not synced.
- **Target machine:** the 8 × A100 server. One environment variable, `NW_ROOT`, sets where data, runs, predictions and logs are stored.

## Code layout
| Path | Lines | Role |
|---|---|---|
| `data/generate.py` | 90 | Exact solutions for heat1d and step_adv1d |
| `data/pdebench.py` | 100 | Readers for the PDEBench HDF5 files |
| `nwidth/config.py`, `paths.py` | 156 | YAML configs, merging, run ids, `NW_ROOT` folders |
| `nwidth/datasets.py` | 64 | Data cache, train/val/test splits, training sets nested across D |
| `nwidth/svd.py` | 340 | POD spectrum; rank-r surrogate curves e_proj and e_reg (k-NN, ridge, ridge with products, MLP); r*(D) |
| `nwidth/models/` | 380 | FNO, patch transformer, DeepONet, PCA-Net, NOMAD |
| `nwidth/param.py` | 80 | SP, μP and Depth-μP parameter groups; learning-rate schedule |
| `nwidth/diagnostics.py` | 107 | Effective rank, plateau-width fit (hinge) with bootstrap interval, autoencoder sweep |
| `nwidth/analysis.py` | 292 | The frozen readings: before/after a doubling, w*(D), saturating depth, P1 slope, P7 shift, training-length check, depth-block width |
| `nwidth/train.py` | 341 | One run: training, checkpoint and resume, evaluation |
| `scripts/sweep.py` | 175 | Turns a sweep YAML into a list of runs (the manifest); blocks built `from` other blocks, `--blocks` |
| `scripts/launch.sh` | 78 | Runs the manifest across the GPUs, several runs per GPU |
| `scripts/predict.py` | 429 | Freezes predictions P1–P8 (P2 as restated on 2026-12-23, the baseline change of 2026-12-28, the rules of 2026-12-28 and 2026-12-30) in a dated JSON file before the sweeps; `--from` for a rule change with the same r* |
| `scripts/baseline_check.py` | 146 | Laptop evidence for a baseline change, embedded in the predictions file; includes the exact-feature check on heat |
| `scripts/summarize.py` | 186 | Results table and CSV file; with `--predictions`, the P2 check (`p2.csv`), before and after any doubling |
| `scripts/analyse.py` | 191 | `steps-check` (writes the doubled blocks), `plateaus`, `p1`, `p7`, `depth-width` |

## Datasets
| Task | Source | Grid | Input → output | Train pool / val / test | D values | Cache size |
|---|---|---|---|---|---|---|
| heat1d | Generated, exact Fourier solution | 256 | u₀ and diffusivity κ ∈ [0.005, 0.05] → u(T = 0.1) | 16,384 / 512 / 512 | 64, 256, 1k, 4k, 16k | 54 MB |
| step_adv1d | Generated, exact solution | 256 | Top-hat u₀ and speed ∈ [0.5, 1.5] → u(T = 1) | 16,384 / 512 / 512 | 64, 256, 1k, 4k, 16k | 54 MB |
| advection1d | PDEBench, β = 1.0 | 1,024 | u(t = 0) → u at the last saved time | 9,000 / 500 / 500 | 100, 300, 1k, 3k, 9k | ≈ 82 MB |
| burgers1d | PDEBench, ν = 0.001 | 1,024 | Same as advection1d | 9,000 / 500 / 500 | 100, 300, 1k, 3k, 9k | ≈ 82 MB |
| darcy2d | PDEBench, β = 1.0 | 128 × 128 | Coefficient field → pressure | 9,000 / 500 / 500 | 100, 300, 1k, 3k, 9k | ≈ 1.3 GB |
| swe2d | PDEBench, radial dam break | 128 × 128 | Water height at t = 0 → at the last saved time | 900 / 50 / 50 | 100, 300, 900 | ≈ 131 MB |

- **Generated tasks:** each one is built in under 1 s on first use. Both sizes were measured.
- **PDEBench download sizes, estimated from the array shapes:**
  - 1D advection: 10,000 cases × 201 time steps × 1,024 points, about 8.2 GB for each value of β.
  - 1D Burgers: the same shape, about 8.2 GB for each value of ν.
  - 2D Darcy: about 1.3 GB.
  - 2D shallow water: 1,000 × 101 × 128 × 128, about 6.6 GB.
- **PDEBench file names:** the files go in `$NW_ROOT/pdebench/` under the names listed in `data/pdebench.py`.
- **Expected n-width decay:**
  - heat1d and darcy2d: exponential.
  - step_adv1d: about r^−½.
  - advection1d: fast algebraic.
  - burgers1d: slow, because of shocks.
  - swe2d: in between.

## Models
| Model | Default size | Parameters at default (1D, 256 points) | Width 16 → 1024 |
|---|---|---|---|
| FNO | 64 channels, 4 Fourier layers, 16 modes (12 in 2D) | 0.55 M | 1D: 0.04 M → 139 M; 2D: 0.59 M → **2.42 B** |
| Patch transformer | d_model 128, 6 blocks, patch 8, head dim 32 | 1.20 M | 0.02 M → 76 M (1D and 2D) |
| DeepONet | 64 trunk functions, 3 layers of 128 | 0.15 M | 0.14 M → 0.40 M |
| PCA-Net | Every input direction (up to 1,024), output rank 32, 3-layer MLP of width 128, ridge 1e-3; inputs and outputs each on one shared scale | 0.10 M | 0.01 M → 2.7 M |
| NOMAD | 3 layers of 128, latent size 8 | 0.13 M | not swept |

- **Depth sweep (2 → 32 blocks at width 128):**
  - FNO: 1.1 M → 17 M in 1D, 19 M → 303 M in 2D.
  - Transformer: 0.4 M → 6.4 M.
- **Memory risk:** at width 1024, the 2D FNO needs about 39 GB in fp32 for weights, gradients and AdamW state, and about 66 GB once activations are included. That fits only on an 80 GB A100 (see "Server run").

## Training defaults (`configs/defaults.yaml`)
- **Optimizer and schedule:** AdamW with learning rate 1e-3 and no weight decay; batch size 32; 5,000 steps; 5% linear warm-up, then cosine decay; gradient clipping at 1.0.
- **Loss:** MSE on data standardized per channel.
- **Reported error:** relative L2 error, Σ‖f − u‖² / Σ‖u‖², in the original units. It is reported on training data (up to 1,024 cases), validation and test.
- **Evaluation and checkpoints:** errors are recorded every 250 steps, and a checkpoint is saved every 1,000 steps.
- **GPU settings:** bf16 autocast and `torch.compile` are used on CUDA only.
- **Parametrization:**
  - SP is the default.
  - μP uses base width 32.
  - Depth-μP uses base depth 2, with residual blocks scaled by √(base depth / depth).
- **Seeds:** the seed sets which D training cases a run uses (nested across D), the initialization and the batch order.

## Diagnostics
- POD spectrum, and the cross-validated POD error e_CV(r, D) averaged over 2 random half-splits.
- r*(D), decided on 2026-12-23: the smallest r within 2% (frozen; 1% and 5% only as a sensitivity check) of the minimum validation error of a rank-r surrogate. That surrogate uses the POD basis of the D training cases and one regressor (k-NN, ridge, ridge with products or an MLP, picked once per task and D on an inner 80/20 split, then refit on all D cases) on every input direction.
- Ridge with products, added on 2026-12-28: ridge on the input features and their products with the scalar input (κ on heat1d, the speed on step_adv1d) to the powers 1–3, the power and penalty chosen per coefficient by leave-one-out. It is added because FNO beat the old baseline by 12–13× on heat in the laptop rerun, which broke the heat control. PDEBench tasks have no scalar input, so they keep the other three.
- Effective rank (Roy and Vetterli) of the last-layer features, computed on at most 20,000 rows.
- Plateau width w*(D): a hinge fit on log width, with a 90% bootstrap interval from 1,000 resamples.
- An autoencoder sweep over latent sizes 1–16, which estimates the nonlinear width.

## Server run
There are two plans: **minimum** (1,362 runs, about 66 GPU-hours plus any doubled runs; the proposal says about 85) and **core** (3,660 runs, about 384 GPU-hours; the proposal says about 380). Both width blocks include DeepONet and PCA-Net, because P2 is claimed for linear-decoder models. The GPU-hours count PCA-Net at the block's 4 minutes per run, so they are an upper bound: PCA-Net is a small MLP.

**Order (agreed 2026-12-28):** run minimum first. It tests the new heat baseline on server data before core depends on it. Move to core once P1, P2 and P5 look sound. Core contains the 1,320 main minimum runs, but results are stored per plan (`runs/<sweep>/`), so those runs would be trained again under core unless they are copied across.

**Settings in every run:** the full grids and data sizes from the Datasets table, 5,000 steps, batch size 32, seeds 0, 1 and 2, and every D value of the task. The generated tasks use 64–16,384 and the PDEBench 1D tasks and darcy2d use 100–9,000, 5 values each; swe2d uses 100, 300 and 900.

### Data to download into `$NW_ROOT/pdebench/`
| File | Task | Size |
|---|---|---|
| `1D_Advection_Sols_beta1.0.hdf5` | advection1d | ≈ 8.2 GB |
| `1D_Burgers_Sols_Nu0.001.hdf5` | burgers1d | ≈ 8.2 GB |
| `2D_DarcyFlow_beta1.0_Train.hdf5` | darcy2d | ≈ 1.3 GB |
| `2D_rdb_NA_NA.h5` | swe2d | ≈ 6.6 GB |

- **Downloads:** about 24 GB in total. Only core needs them; minimum uses the generated tasks only.
- **Generated data:** the server builds the two generated datasets itself on first use (2 × 54 MB).

### Run blocks
In this table, "GPU memory" is the peak memory of one run: fp32 weights, gradients, AdamW state and activations at batch 32. It is an upper bound, because bf16 makes activations smaller. "Saved models" is the total size of the `model.pt` files that the block leaves on disk.

| Plan / block | Tasks | Models | What varies | Runs | Largest model | GPU memory | Saved models | GPU-h |
|---|---|---|---|---|---|---|---|---|
| minimum / width | heat1d, step_adv1d | FNO (4 layers), transformer (6 blocks), DeepONet (3 layers), PCA-Net (3 layers) | width 16–1024 (7 values) × D | 840 | FNO w1024, 139 M | 3.1 GB | 36 GB | 56 |
| minimum / depth | heat1d, step_adv1d | FNO, transformer at w\*(16,384) of each task and model (placeholder 128) | depth 2–32 (5 values) × D | 270 | FNO depth 32, 17 M at w128 | 0.6 GB | 5 GB | 18 |
| minimum / mup | step_adv1d | FNO, transformer, μP | width × D | 210 | FNO w1024, 139 M | 3.1 GB | 17 GB | 28 |
| minimum / training-length checks | as their blocks | width and μP blocks at w1024, depth block at depth 32; D = 16,384; 10,000 steps | – | 24 + 6 + 12 | FNO w1024, 139 M | 3.1 GB | 8 GB | 13 |
| **minimum, total** | | | | **1,362** | | | **66 GB** | **115** |
| minimum, doubled runs | only where a check gains 5% or more | every width (or depth), every D, 10,000 steps | – | 105 per model (75 for depth) | | | | twice their 5,000-step cost |
| core / width_1d | 4 1D tasks | FNO, transformer, DeepONet, PCA-Net | width × D | 1,680 | FNO w1024, 139 M | 4.0 GB | 70 GB | 112 |
| core / depth_1d | 4 1D tasks | FNO, transformer, DeepONet at width 128 | depth × D | 840 | FNO depth 32, 17 M | 1.7 GB | 11 GB | 56 |
| core / width_2d | darcy2d, swe2d | FNO (12 modes), transformer | width × D | 336 | **FNO w1024, 2.42 B** | **≈ 66 GB** | 320 GB | 84 |
| core / depth_2d | darcy2d, swe2d | the same, at width 128 | depth × D | 216 | FNO depth 32, 303 M | ≈ 24 GB | 54 GB | 54 |
| core / mup_width | heat1d, step_adv1d | FNO, transformer, μP | width × D | 420 | FNO w1024, 139 M | 3.1 GB | 34 GB | 56 |
| core / lr_grid | heat1d, step_adv1d | FNO, transformer | width × learning rate (3e-4, 3e-3), D = 1,024 | 168 | FNO w1024, 139 M | 3.1 GB | 14 GB | 22 |
| **core, total** | | | | **3,660** | | | **503 GB** | **384** |

The depth blocks use width 128 for now. Change it to the plateau width once the width blocks have measured it.

### What the server needs
- **Disk:**
  - about 24 GB of downloads and 2 GB of data caches;
  - saved models: 66 GB for minimum (plus any doubled runs), or 503 GB for core;
  - the 24 runs of the 2D FNO at width 1024 alone take 232 GB;
  - while it trains, a run's checkpoint can be up to 3 times its model size (29 GB for the largest).

  Plan for about 0.1 TB free for minimum and 0.6 TB for core.
- **GPU memory:**
  - All 1D runs need 4 GB or less, so 4 can share a GPU (`--per-gpu 4`).
  - The 2D FNO at width 1024 needs an 80 GB A100 to itself, and it does not fit on a 40 GB A100.
  - The 2D FNO at width 512 (≈ 21 GB) and at depth 32 (≈ 24 GB) can run 3 to a GPU.
  - So run the 2D runs from their own manifest with `--per-gpu 1`, for example `grep -E "darcy2d|swe2d" manifest.txt > manifest_2d.txt`.
- **Host RAM:** each worker holds its task's data in memory, at most 1.3 GB (darcy2d), so 32 workers need up to about 42 GB.
- **Time:**
  - On 8 GPUs, minimum takes at most about 13 hours and core about 48 hours. These come from per-run estimates in the proposal, not from measurements.
  - Arithmetic is not the limit. The counted FLOPs (FFTs not included) are 2.3 × 10¹⁷ for minimum and 4.4 × 10¹⁸ for core, about 1 and 12 GPU-hours at 100 TFLOP/s.
  - Measure real run times first by timing the largest runs on one GPU.

## Small tests: laptop only, already run
- **Data:** the two generated tasks with smaller sizes: a 128-point grid (instead of 256), a training pool of 1,024 cases (instead of 16,384), and 128 validation and 128 test cases (instead of 512).
- **smoke:** heat1d and step_adv1d × PCA-Net, DeepONet, FNO (4 layers) and transformer (2 blocks) × width 16 and 64 × D = 64 and 512, seed 0, 400 steps (instead of 5,000). That is 32 runs, about 1 minute on the laptop CPU, 4 runs at a time.
- **p2_laptop:** the same 32 runs at 2,000 steps, for the laptop P2 comparison. Its predictions were frozen first: `predictions/predictions_2026-12-23_laptop.json`. The heat control failed against them, and `predictions/evidence_2026-12-28_laptop.json` holds the rerun with the new baseline and the exact-feature check.
- **Purpose:** the numbers show that the code works from start to finish. They are not results for the paper.

## Run outputs (`$NW_ROOT/runs/<sweep>/<run id>/`)
- `config.yaml`: the resolved config, enough to repeat the run.
- `meta.json`: git commit, package versions, parameter count and FLOPs per step.
- `metrics.csv`: loss, training error and validation error at each evaluation.
- `final.json`: final errors, effective ranks and the PCA-Net error floor.
- `model.pt`: final weights and normalization.
- `DONE`: written last.

A killed run resumes from `ckpt.pt`, and a run that has `DONE` skips itself.

## Commands
```bash
export NW_ROOT=/data/nwidth
mkdir -p $NW_ROOT/predictions && cp predictions/*.json $NW_ROOT/predictions/   # 1. the frozen predictions (minimum: already made)
python scripts/sweep.py configs/sweeps/minimum.yaml --dry-run      #    run count and GPU-hours
python scripts/sweep.py configs/sweeps/minimum.yaml --blocks width,mup,steps_check,steps_check_mup > stage1.txt  # 2. stage 1
bash scripts/launch.sh stage1.txt --gpus 0-7 --per-gpu 4           # 3. run on the server
python scripts/summarize.py minimum --predictions $NW_ROOT/predictions/predictions_2026-12-30_minimum_v2.json  # 4. results and P2
python scripts/analyse.py steps-check minimum --write              # 5. doubled blocks, if any (then run them)
python scripts/analyse.py depth-width minimum                      # 6. depth widths; then stage 2: depth,steps_check_depth
python -m pytest                                                # tests
```

## Status
- **Tested on CPU:** all 61 tests pass (2 of them only with a GPU). The smoke sweep (32 runs, 400 steps) and the p2_laptop sweep (32 runs, 2,000 steps) finished with no failures; relaunching skips finished runs.
- **Not tested:**
  - the PDEBench readers, because no files have been downloaded;
  - the μP coordinate check;
  - Depth-μP.
- **Decided on 2026-12-23:** the definition of r*(D) and the restated P2 (see "Diagnostics"). The heat1d initial data stays as it is (64 random coefficients).
- **Decided on 2026-12-28:** ridge with products in the baseline; PCA-Net in the width blocks (no new P2 restatement); minimum plan first. The minimum predictions are frozen in `predictions/predictions_2026-12-28_minimum.json`, made on the laptop, with the change and laptop evidence inside. Each task's data checksum is in the file; on the server, check that it matches before training.
- **Decided on 2026-12-28 and 2026-12-30:** the training-length check and doubling rule, verdicts on "after" with "before" next to them, P7 also at matched steps, the P1 reading and the depth-block width (`TRAINING_LENGTH`, `P1_READING`, `DEPTH_WIDTH`). The predictions in force are `predictions/predictions_2026-12-30_minimum_v2.json`: the r*(D) of the 2026-12-28 file, checked by checksum, with these rules.
- **Git:** the repo is public on GitHub (`serrysibaee/nwidth-plateau`); runs record the commit they were made from.
