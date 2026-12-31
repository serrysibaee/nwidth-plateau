# CLAUDE.md: nwidth-plateau

Context for Claude Code sessions on this repo, especially the GPU server. It is written as of 30 December 2026. Read `README.md` for the workflow and `TECHNICAL.md` for sizes, memory, disk and run counts. This file holds what those two do not: the agreed rules, the history of decisions, the current state and the next steps.

## The project
- **Paper:** "Why wider PDE surrogates stop improving: a Kolmogorov-width theory of the width plateau".
- **Claim:** a neural PDE surrogate's validation error stops improving with width at a plateau width w*(D). That width is set by the data-limited rank r*(D) of the solution set (POD, which is a proxy for the Kolmogorov n-width), not by optimisation. Depth helps on transport tasks, but not on smooth ones.
- **People:** the user runs the experiments with their supervisor. Protocol decisions come from the supervisor, and the user pastes the answers into the chat. Treat a pasted supervisor answer as the decision. Never decide a protocol question alone; ask.
- **How to report:** short, precise Markdown with tables for numbers, in plain language. Give a recommendation, not a survey of options. Report failures and caveats plainly, with the numbers.

## Predictions (frozen in `predictions/`, built by `scripts/predict.py`)
**The file in force is `predictions/predictions_2026-12-31_minimum_v2.json`.** It has the r\*(D) of `predictions_2026-12-28_minimum.json`, unchanged and checked by checksum, plus the rules agreed on 2026-12-28 and 2026-12-30. It adds the w\* reading and the PCA-Net check of 2026-12-31, both made **after** the 5,000-step runs of stage 1 were seen. The file frozen before stage 1 is `predictions_2026-12-30_minimum_v2.json`; it replaced `predictions_2026-12-30_minimum.json` (same day, before any server run), whose doubling rule covered only the widths from w\* up.

| | Statement | Fails if |
|---|---|---|
| P1 | The plateau width w*(D) tracks r*(D) | w* is the same at every D on step advection, or the slope of log w* against log D is outside 0.142–0.568 (half to twice the slope of log r* from the data, 0.284) |
| P2 | Restated on 2026-12-23 (below) | A wide, shallow DeepONet or PCA-Net beats e_reg(r*(D), D) by more than 2x on any task |
| P3 | Past w*, training error keeps falling while validation error stays flat | Validation error keeps falling past w* by more than seed noise |
| P4 | The effective rank of validation predictions saturates near r*(D) as width grows | It keeps rising with width past w* |
| P5 | Depth gain G(D) ≤ 1.1 on smooth tasks; G grows with D on transport tasks | Depth helps heat and advection equally, or G does not grow with D on advection |
| P6 | Depth saturates at a depth that does not depend on D | The saturating depth grows steadily with D |
| P7 | Under μP the plateau moves by at most one width step | μP removes the plateau |
| P8 | Optional AeroZoo check | Not computed |

**P2 as restated on 2026-12-23 (`P2_RESTATED` in `scripts/predict.py`):**
- **Statement:** for linear-decoder models (DeepONet, PCA-Net), the validation error of a wide, shallow model is within 1.5x of e_reg(r*(D), D) on every task and D.
- **Wide, shallow model:** the widest width in the sweep, at the shallowest depth run at that width, with SP and the default learning rate. Take the median over seeds.
- **"Within 1.5x" is read both ways:** at most 1.5x worse and at most 1.5x better. A model that beats the baseline by 1.5–2x is "not met", and only more than 2x is "fails".
- **Heat control:** on heat1d no model of any kind beats the baseline by more than 2x. If one does, the baseline is too weak: strengthen it and recompute r* before reading P1 or P2.
- **Nonlinear rule:** if FNO or the transformer beats the baseline by more than 2x on step advection, this is read as nonlinear reconstruction (Lanthaler, Molinaro, Hadorn and Mishra, ICLR 2023), not as a failure. P2 is then claimed for linear decoders only, and the paper says so.
- **Where the checks live:** `scripts/summarize.py <sweep> --predictions <file>` applies all of these and writes `p2.csv`, before and after any doubling.

**Rules of 2026-12-28 and 2026-12-30 (`TRAINING_LENGTH`, `P1_READING`, `DEPTH_WIDTH` in `scripts/predict.py`; `scripts/analyse.py` carries them out):**
- **Training-length check:**
  - For each task and model, the widest width (1,024) at the largest D runs again with 10,000 steps instead of 5,000, 3 seeds (blocks `steps_check`, `steps_check_mup`). The depth block does the same at depth 32 (block `steps_check_depth`).
  - If the median validation error improves by less than 5%, nothing is doubled for that task and model.
  - If it improves by 5% or more, the whole task and model is rerun with twice the steps: every width (or every depth) at every D, so each curve has a single step count. At most one doubling.
  - Doubled runs are new runs: the learning-rate schedule stretches to the new length.
  - μP and the standard parametrisation are checked on their own.
- **Verdict stage (chosen 2026-12-30, before any server result):** verdicts are read on "after", where the doubled points take the doubled runs, with "before" (5,000 steps everywhere) next to them.
  - A width series takes only width doublings, and a depth series only depth doublings, so each keeps one step count.
  - If only one of μP and the standard parametrisation is doubled, P7 is also reported at matched steps (the "before" stage).
  - The saturating depth that P5 and P6 read is refitted on "after".
- **P1 reading:**
  - The slope test applies to the transport tasks (step_adv1d), for FNO and the transformer, each on its own. The heat slope and the other models' slopes are reported only.
  - w\*(D) is read by its definition since 2026-12-31 (next item), not by the hinge fit. A D whose w\*, rounded to the nearest grid width in log scale, is 16 or 1,024 is flagged and left out of the fit.
  - A 90% bootstrap interval of the slope, resampling seeds at each width and D, is reported next to the band.
  - "Same at every D" uses the nearest grid width.
  - Theory's 0.5 is kept as a reference only.
- **w\* reading (`W_STAR_READING`, 2026-12-31, after seeing stage 1):** w\*(D) is the smallest width whose seed-mean error is within one seed standard deviation of the best width's (`plateau_by_noise`). It is used everywhere: P1, both curves in P7, the saturating depth in P5 and P6, and the depth-block width. Always report the hinge-fit value next to it.
  - **Why:** at small D the error rises again with width, and the hinge fit assumes it stays flat (FNO, step, D = 256: definition 32, hinge 704).
  - **Effect on the 5,000-step runs:** P1 slope for FNO 0.55 (hinge −0.42), for the transformer 0.45 (hinge 0.09); both verdicts go from fails to holds. FNO step-advection depth width 128 → 512.
  - **Caveat:** in fake data with a flat plateau, the definition picks too wide a w\* in about 36% of draws with 3 seeds and 24% with 5, and a series with no trend lands inside the P1 band 18% of the time.
  - **Caveat:** the transformer's slope on heat is 0.50, where r\* predicts 0.08. Report it with P1.
- **PCA-Net (`PCANET_CHECK`, 2026-12-31):** its ridge penalty (1e-3) drove the weights to zero on step advection. It must pass a training check first: the loss falls, and the error is within about 10% of the baseline's own MLP at the same rank and D. Until then P2 is reported for DeepONet only. Even then it is no independent evidence for P2, because it agrees with the linear baseline by construction; DeepONet is the real test. The paper says so.
- **PCA-Net's ridge (`PCANET_RIDGE`, 2026-12-31, before its runs):** one value per task and D, never per width, chosen on the inner 80/20 split of the training cases (seed 0) that also picks the baseline's regressor. Lowest geometric mean of the inner error over all widths, from 0, 1e-6, 1e-5, 1e-4, 1e-3 (`configs/sweeps/pcanet_ridge.yaml`, `scripts/pcanet_ridge.py`). The validation cases are not used.
  Chosen on 2026-12-31 (350 runs), blocks `width_pcanet_*` and `steps_check_pcanet_*`:

  | Ridge, D = | 64 | 256 | 1,024 | 4,096 | 16,384 |
  |---|---|---|---|---|---|
  | heat1d | 1e-05 | 1e-06 | 0 | 0 | 0 |
  | step_adv1d | 0.001 | 0.001 | 0.0001 | 0 | 0 |

- **Extra seeds (`EXTRA_SEEDS`, 2026-12-31, before their runs):** seeds 3 and 4 for FNO and the transformer (standard parametrisation) on step_adv1d, at every width and D (P1; the transformer at 5,000 and 10,000 steps) and every depth and D (P5). Blocks `width_seeds`, `doubled_width_seeds_step_adv1d_transformer` and `depth_seeds`. The training-length decisions stay on seeds 0 to 2. If a depth check doubles one of these models, add seeds 3 and 4 at 10,000 steps too.
- **Depth-block width:** one width per task and model: that model's w\* at the task's largest D (16,384; 9,000 for PDEBench, 900 for shallow water) after any width doubling, rounded up to the grid. If w\* is at 1,024, use 1,024 and flag it. The depth block launches once stage 1 and its doublings are done.

## Rules that never change without the user's explicit agreement
1. **Predictions are frozen before the runs they are compared with.**
   - Never edit a file in `predictions/`.
   - A rule change means a new dated predictions file, made with `predict.py`. Use `--from <earlier file>` when r* does not change. The file records the change, the date, the reason and the evidence, and it is committed before the runs.
2. **r\*(D):** the smallest r whose e_reg(r) is within `TOL = 0.02` of its minimum. 1% and 5% are a sensitivity check only.
   - e_reg(r) is the validation error of a rank-r surrogate: the POD basis of the D training cases, each coefficient predicted by one regressor, then reconstructed.
   - The regressor is picked **once per task and D**, never per rank, on an inner 80/20 split. It is then refit on all D cases.
   - The candidates are `knn`, `ridge`, `ridge_prod` and `mlp` (`nwidth/svd.py`).
   - The argmin of e_proj is never used, because nested bases make it always the full rank.
3. **Kept word for word:** `P2_RESTATED` (2026-12-23), `BASELINE_CHANGE` (2026-12-28), `TRAINING_LENGTH`, `P1_READING` and `DEPTH_WIDTH` (2026-12-28 and 2026-12-30), `W_STAR_READING`, `PCANET_CHECK`, `PCANET_RIDGE` and `EXTRA_SEEDS` (2026-12-31) in `scripts/predict.py`.
4. **Plan order:** the **minimum** plan runs first. Move to **core** only once P1, P2 and P5 look sound, and once the user has confirmed an 80 GB A100 and about 0.6 TB of free disk.
5. **No silent fixes:** if a result looks wrong, report it with numbers before changing code, configs or the protocol.

## Decision history
- **2026-12-21:** repo built; 24-run laptop small test.
- **2026-12-23 (supervisor):**
  - r\*(D) is redefined as above (the proposal's argmin of e_CV was degenerate).
  - kNN is no longer the only regressor: ridge and an MLP join it, chosen once per task and D.
  - The 2% tolerance is frozen.
  - P2 is restated and committed, with its date, before the rerun.
  - PCA-Net uses every input direction plus a ridge penalty, an explicit L2 term in the loss, because AdamW weight decay scales with lr × steps.
  - DeepONet is added to the minimum width block.
- **2026-12-23, laptop rerun (`p2_laptop`: 128-point grid, 2,000 steps, seed 0):** FNO beat the baseline by 13x (D = 64) and 12x (D = 512) on heat, so the control was violated.
- **2026-12-28 (supervisor):**
  - **New candidate:** `ridge_prod`, which is ridge on the input features and their products with the scalar input (κ on heat, the speed on step advection) to the powers 1–3. The power and penalty are chosen per coefficient by leave-one-out. PDEBench tasks have no scalar input, so they keep the other three.
  - **Exact-feature check:** a one-off check with the exact features a_k·exp(−κ(2πk)²T) (diagnostic only).
  - **PCA-Net:** added to the width blocks, with no new P2 restatement.
  - **Order:** minimum plan first.
  - **Repo:** created, then made public at the user's request.
- **2026-12-28 (supervisor, second round):**
  - **Training length:** the proposed rules were rejected. A rule on training error favours wide models, and a rule on validation error over the last 1,000 steps fires on the learning-rate decay. They were replaced by the check at the widest width and largest D (above).
  - **P1:** the slope from the data, plus the edge exclusion and the bootstrap interval.
  - **Depth width:** one per task and model, at the largest D.
- **2026-12-30 (supervisor):** the μP block gets its own check; the depth block gets the depth-32 check, with its saturating depth refitted after doubling; verdicts are read on "after" with "before" next to them; P7 is also reported at matched steps.
- **2026-12-30 (supervisor, later the same day, before stage 1):** a doubling covers every width and every D of that task and model (every depth in the depth block; the same for μP), not only from w\* up. Mixing 5,000 and 10,000 steps in one curve could shift w\*.
- **2026-12-30 (first server session, before stage 1), two GPU bugs fixed:**
  - **FNO inverse FFT:** on large inputs (batch × width × n above about 2^19) cuFFT does not ignore the imaginary part of the zero frequency, as the CPU does, and the layer output was 13–20% off. Widths up to 64 were evaluated wrongly, and widths from 128 were also trained that way, which made a false drop in error between 64 and 128. `fno._irfft` sets that part to zero; a test compares CPU and GPU.
  - **Resume:** `train.py` moved the random state to the GPU, and resuming crashed.
- **2026-12-31 (supervisor, after stage 1 at 5,000 steps):** w\* is read by its definition everywhere, with the hinge values next to it; the depth widths and P7 follow it; PCA-Net's pass test is the baseline's MLP.
- **2026-12-31 (stage 1):** 1,080 runs, none failed. The training-length check doubled 7 of 10 series (stage 1b); not FNO on step advection (4.2%) nor PCA-Net.

**Laptop evidence for 2026-12-28 (`predictions/evidence_2026-12-28_laptop.json`):**

| Task, D | Old baseline | New baseline | Exact features | FNO | DeepONet | PCA-Net |
|---|---|---|---|---|---|---|
| heat, 64 | 4.29e-3 | 4.18e-4 (r* 12) | 3.8e-7 | 3.31e-4 (beats new by 1.26x) | 3.4e-2 | 1.35e-2 |
| heat, 512 | 2.35e-4 | 8.70e-6 (r* 21) | 5.7e-10 | 1.97e-5 (0.44x) | 1.5e-2 | 1.15e-2 |
| step, 64 | 0.193 | 0.203 (r* 3) | – | 2.9x | 1.49x (holds) | 0.38x |
| step, 512 | 0.0937 | 0.0937 (r* 3) | – | 316x (nonlinear rule) | 1.99x (not met) | 0.76x (holds) |

- **Reading:** the heat control holds with the new baseline. The exact features show that the old regressor was the limit, not linear reconstruction.
- **Caveat:** on heat the linear decoders sit far above the new baseline at 2,000 steps. That reads as "P2 not met", not "fails". Report it as it is; do not reinterpret it.
- **Training-length evidence:** on the 32 p2_laptop runs, a drop of more than 5% over the last quarter of training occurs in 8 runs in validation error and in 18 in training error, most of the difference at D = 64.

## Current state (2026-12-30)
- **Tests:** all 61 pass on the CPU and on an A100 (2 need a GPU).
- **Server check run (2026-12-30, A100 80 GB, torch 2.11):** the data match the frozen checksums; bf16 and compile change the error by about 1% or less; the μP coordinate check is flat (output slope 0.04 for FNO, 0.07 for the transformer).
- **Laptop (CPU only):** The smoke and `p2_laptop` sweeps ran with no failures. `scripts/analyse.py` was run end to end on fake stage-1 and stage-2 results (doublings, depth widths, saturating depth, P1, P7, P2).
- **Predictions in force:** `predictions/predictions_2026-12-31_minimum_v2.json` (sha256 starts `6148494d6f98`, made from commit `18e641e`). r\*(D) and the data checksums are those of `predictions_2026-12-28_minimum.json` (sha256 `e0b6829e2f3e…`; data: heat1d `3261a05c326a…`, step_adv1d `a982ff5ae1b2…`).

| Task | D = 64 | 256 | 1,024 | 4,096 | 16,384 | Slope of log r* (theory) |
|---|---|---|---|---|---|---|
| heat1d r* | 13 | 20 | 21 | 22 | 22 | 0.083 (0, grows like log D) |
| heat1d e_reg(r*) | 2.6e-4 | 7.5e-6 | 3.0e-6 | 2.4e-6 | 2.2e-6 | |
| step_adv1d r* | 3 | 5 | 7 | 9 | 16 | 0.284 (0.5); P1 band 0.142–0.568 |
| step_adv1d e_reg(r*) | 0.15 | 0.10 | 0.066 | 0.040 | 0.021 | |

- **Never tested:**
  - the PDEBench readers (no files downloaded; core only);
  - Depth-μP (not used by minimum or core).
- **Minimum plan:** 1,362 runs, at most about 66 GPU-hours, plus any doubled runs. The per-run minutes are those of the largest model, measured alone on an A100, so this is an upper bound.
  - Stage 1 (width, mup, steps_check, steps_check_mup): 1,080 runs, at most about 46 GPU-hours.
  - Stage 2 (depth, steps_check_depth): 282 runs, at most about 20 GPU-hours.
  - A check that fires adds 105 runs for that model (75 in the depth block) at twice the cost.
  - Every run needs at most about 3.1 GB of GPU memory, so memory is not the limit. Speed is: 4 at once is almost 4x faster for FNO w128 and the transformer w256, but slower than one at a time for FNO from w512 and the transformer at w1024. Run FNO and transformer runs at w512 and w1024 with `--per-gpu 1`, the rest with `--per-gpu 4`.
- **Caveat on the check:** with 3 seeds, the 5% line is noisy. In fake data with 2% seed noise, a true 3% gain set off a doubling about one time in four. Report the improvement with the per-seed values when a check is near 5%.

## Open decisions (ask the user; do not settle them alone)
1. **P7:** settled on 2026-12-31: the shift is in grid steps between the two w\* read by the definition.
2. **P5 and P6 details:** the definition of the depth gain G(D) and of "grows steadily" are not written in code yet. Agree them before the depth results are read.
3. **Extra seeds:** settled on 2026-12-31 (`EXTRA_SEEDS`).
4. **GPU count:** 2–4 A100 80 GB. Use what the user has; ask if unsure.

## Server workflow
**Setup, once:**
```bash
git clone https://github.com/serrysibaee/nwidth-plateau.git && cd nwidth-plateau
python3 -m venv ~/.venvs/nwidth && source ~/.venvs/nwidth/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cuXXX   # match nvidia-smi
pip install -r requirements.txt
export NW_ROOT=/path/with/0.1TB/nwidth        # also in ~/.bashrc
git config user.name serrysibaee
git config user.email "$(git log -1 --format=%ae)"   # the GitHub no-reply address; never a personal email
```

**Check run, before anything long. Report the results to the user and wait for a go-ahead.**
1. `python -m pytest -q`. It takes about 1 minute, and uses a GPU if one is visible.
2. `python scripts/predict.py --verify predictions/predictions_2026-12-31_minimum_v2.json`. It must print "same data" for both tasks. If it does not, stop and tell the user; never re-freeze predictions to make them match.
3. **GPU smoke run:**
   ```bash
   python scripts/sweep.py configs/sweeps/smoke.yaml > $NW_ROOT/smoke.txt
   bash scripts/launch.sh $NW_ROOT/smoke.txt --gpus 0 --per-gpu 4
   ```
   - Check that `$NW_ROOT/logs/smoke/failed.txt` is empty.
   - Check that the errors are finite and in a sensible range: `python scripts/summarize.py smoke`. It is 400 steps, so the errors are higher than in the table above.
   - Rerun one config with `--no-amp` and check that bf16 changes the error only slightly.
   - If bf16 or compile fails, report it before working around it. `compile` is execution-only and does not change run ids; `amp` does.
4. **Timing:** run the largest minimum runs for 500 steps, one at a time and then 4 at once on one GPU:
   ```bash
   python -m nwidth.train --config <config> --seed 0 --run-dir $NW_ROOT/timing/<name> --set train.steps=500
   ```
   - The runs are FNO, transformer, DeepONet and PCA-Net at w1024, plus FNO at depth 32. Their configs come from `python scripts/sweep.py configs/sweeps/minimum.yaml`, under `$NW_ROOT/sweeps/minimum/configs/`.
   - Read `train_seconds` in `final.json` and scale it to 5,000 steps.
   - Update `est_minutes` in the sweep YAMLs. That field is not in the run ids.
5. **μP coordinate check:** `python scripts/mup_check.py`. For widths 16–1024, it takes a few optimiser steps with `train.param: mup` and with `sp`. and records with forward hooks the RMS of each layer's output. Under μP it should stay roughly flat in width; under SP the output layer grows. If the check fails, tell the user before the μP block runs.

**Stage 1, after the user's OK:** the width and μP blocks and their training-length checks.
```bash
python scripts/sweep.py configs/sweeps/minimum.yaml --blocks width,mup,steps_check,steps_check_mup > $NW_ROOT/stage1.txt
tmux new -d -s runs "bash scripts/launch.sh $NW_ROOT/stage1.txt --gpus 0-1 --per-gpu 4 2>&1 | tee $NW_ROOT/stage1.out"
```
- Run long jobs in their own tmux session, as above, not as a background job of the Claude session, so they survive it.
- **Progress:** logs are in `$NW_ROOT/logs/stage1/` (one `worker<k>.log` per worker, plus `failed.txt`). Count finished runs with `find $NW_ROOT/runs/minimum -name DONE | wc -l`.
- **Interim results:** `python scripts/summarize.py minimum --predictions predictions/predictions_2026-12-31_minimum_v2.json`, at any time.
- **Restarts:** relaunching the same manifest skips finished runs and resumes killed ones from `ckpt.pt`. Rerun the commands in `failed.txt` only after finding the cause.

**Stage 1b, the training-length check (once stage 1 is done):**
1. `python scripts/analyse.py steps-check minimum`. Report the table to the user.
2. If a check says "double", `python scripts/analyse.py steps-check minimum --write`. This appends `doubled_*` blocks to `minimum.yaml`. Commit the YAML, then run the blocks it names:
   ```bash
   python scripts/sweep.py configs/sweeps/minimum.yaml --blocks <the doubled blocks> > $NW_ROOT/stage1b.txt
   ```
   Launch it like stage 1.

**Stage 2, the depth block (once stage 1b is done):**
1. `python scripts/analyse.py depth-width minimum` prints the `task_model_overrides` for the depth block. Show them to the user. These come from the frozen rule, so they need no new decision. Paste them into `minimum.yaml`, commit, then:
   ```bash
   python scripts/sweep.py configs/sweeps/minimum.yaml --blocks depth,steps_check_depth,depth_seeds > $NW_ROOT/stage2.txt
   ```
2. When it is done, run `steps-check` again. It leaves the width doublings alone and adds depth doublings where `steps_check_depth` says so. Run those like stage 1b.

**Analysis (`scripts/analyse.py`; CSVs under `$NW_ROOT/sweeps/minimum/analysis/`):**
- `plateaus minimum`: w\*(D) with its interval. Add `--axis depth` for the saturating depth (P6), and `--stage before` for the other stage.
- `p1 minimum --predictions predictions/predictions_2026-12-31_minimum_v2.json`: P1 slope, band, interval and verdict.
- `p7 minimum`: the μP shift, after and before, with `matched_steps`.
- **Not written yet:** P3 (training against validation error past w\*), P4 (effective rank), P5 (depth gain) and the figures. Agree them with the user.

## Code facts that are easy to get wrong
- **Run ids** are `task_model_w_L_D_lr_param_s<seed>_<hash of the config>`. `train.steps` is in the hash, so a doubled run has its own id. Run ids do not change when the code changes: if a code change alters results, delete the affected runs by their **full** folder names, then rerun. `summarize.py` counts only runs in the sweep's current YAML and leaves stale ones out.
- **Sweep blocks:**
  - `from: <block>` starts from an earlier block (`sweep.resolve_blocks`).
  - `role: steps_check` or `role: doubled` marks the check and doubling blocks. "Before" is the blocks with no role.
  - A grid can be a list of grids.
  - `task_model_overrides` sets one value per task and model.
  - `data.D: largest_from_task` gives the task's largest D.
- **Hinge fit (reported only since 2026-12-31):** when only the smallest grid value is on the falling line, every break between the two smallest values fits equally well. The fit then returns the first one, just above the smallest value, which counts as the smallest edge. That is correct: there the plateau is not located.
  - A plateau that starts exactly at the second value (width 32) is flagged only when seed noise puts the width-32 error at or below the plateau level, about half the time. Expect D = 64 to drop out of the P1 fit now and then for that reason.
- **Data** is cached in `$NW_ROOT/data/<task>_<hash of the task settings>.npz`. The generated tasks are rebuilt from `data_seed`, and `--verify` checks they match.
- **No per-direction whitening:** input PCA features (`svd.input_features`) and PCA-Net share one scale for inputs and one for outputs. Whitening each direction blew up the nearly empty ones, and whitening each output mode stalled PCA-Net training.
- **Parameter and FLOP counting on the meta device:** FNO's `torch.autocast` fails there. Patch it in scratch code only.
- **Core only:**
  - The 2D FNO at w1024 (2.42 B parameters, about 66 GB) needs an 80 GB A100 on its own. Run 2D jobs from a separate manifest with `--per-gpu 1`.
  - The PDEBench files go in `$NW_ROOT/pdebench/` under the names in `data/pdebench.py`. Check the readers on the real files first.
  - Core has no training-length check blocks yet. Add them, as in minimum, before core runs.
- **Tests:** add or update a test with every change, and run the full suite before committing.

## Git and privacy
- **The repo is public:** https://github.com/serrysibaee/nwidth-plateau.
- **Never commit:** data, runs, logs, model files, tokens, personal email addresses, or paths that contain user names.
- **Commit and push only when the user asks.** The exceptions are a new frozen predictions file, which must be committed before the runs it covers, and the `doubled_*` blocks and depth widths, which carry out frozen rules. Tell the user when you do that.
- **Frozen files:** the ones from before 2026-12-28 were made before the repo existed, so their `git_commit` field is null or "nogit". The first commit (`d12bd53`, 2026-12-28) is their timestamp.
