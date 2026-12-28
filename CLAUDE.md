# CLAUDE.md: nwidth-plateau

Context for Claude Code sessions on this repo, especially the GPU server. It is written as of 28 December 2026. Read `README.md` for the workflow and `TECHNICAL.md` for sizes, memory, disk and run counts. This file holds what those two do not: the agreed rules, the history of decisions, the current state and the next steps.

## The project
- **Paper:** "Why wider PDE surrogates stop improving: a Kolmogorov-width theory of the width plateau".
- **Claim:** a neural PDE surrogate's validation error stops improving with width at a plateau width w*(D). That width is set by the data-limited rank r*(D) of the solution set (POD, which is a proxy for the Kolmogorov n-width), not by optimisation. Depth helps on transport tasks, but not on smooth ones.
- **People:** the user runs the experiments with their supervisor. Protocol decisions come from the supervisor, and the user pastes the answers into the chat. Treat a pasted supervisor answer as the decision. Never decide a protocol question alone; ask.
- **How to report:** short, precise Markdown with tables for numbers, in plain language. Give a recommendation, not a survey of options. Report failures and caveats plainly, with the numbers.

## Predictions (frozen in `predictions/`, built by `scripts/predict.py`)
| | Statement | Fails if |
|---|---|---|
| P1 | The plateau width w*(D) tracks r*(D) | w* is the same at every D on step advection, or the slope of log w* against log D is more than 2x off "the slope above" (see Open decisions) |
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
- **Where the checks live:** `scripts/summarize.py <sweep> --predictions <file>` applies all of these and writes `p2.csv`.

## Rules that never change without the user's explicit agreement
1. **Predictions are frozen before the runs they are compared with.**
   - Never edit a file in `predictions/`.
   - A rule change means a new dated predictions file, made with `predict.py`. It records the change, the date, the reason and the evidence (the `BASELINE_CHANGE` and `baseline_check.py` pattern), and it is committed before the runs.
2. **r\*(D):** the smallest r whose e_reg(r) is within `TOL = 0.02` of its minimum. 1% and 5% are a sensitivity check only.
   - e_reg(r) is the validation error of a rank-r surrogate: the POD basis of the D training cases, each coefficient predicted by one regressor, then reconstructed.
   - The regressor is picked **once per task and D**, never per rank, on an inner 80/20 split. It is then refit on all D cases.
   - The candidates are `knn`, `ridge`, `ridge_prod` and `mlp` (`nwidth/svd.py`).
   - The argmin of e_proj is never used, because nested bases make it always the full rank.
3. **Kept word for word:** `P2_RESTATED` (2026-12-23) and `BASELINE_CHANGE` (2026-12-28) in `scripts/predict.py`.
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

**Laptop evidence for 2026-12-28 (`predictions/evidence_2026-12-28_laptop.json`):**

| Task, D | Old baseline | New baseline | Exact features | FNO | DeepONet | PCA-Net |
|---|---|---|---|---|---|---|
| heat, 64 | 4.29e-3 | 4.18e-4 (r* 12) | 3.8e-7 | 3.31e-4 (beats new by 1.26x) | 3.4e-2 | 1.35e-2 |
| heat, 512 | 2.35e-4 | 8.70e-6 (r* 21) | 5.7e-10 | 1.97e-5 (0.44x) | 1.5e-2 | 1.15e-2 |
| step, 64 | 0.193 | 0.203 (r* 3) | – | 2.9x | 1.49x (holds) | 0.38x |
| step, 512 | 0.0937 | 0.0937 (r* 3) | – | 316x (nonlinear rule) | 1.99x (not met) | 0.76x (holds) |

- **Reading:** the heat control holds with the new baseline. The exact features show that the old regressor was the limit, not linear reconstruction.
- **Caveat:** on heat the linear decoders sit far above the new baseline at 2,000 steps. That reads as "P2 not met", not "fails". Report it as it is; do not reinterpret it.

## Current state (2026-12-28)
- **Laptop (CPU only):** all 45 tests pass. The smoke and `p2_laptop` sweeps ran with no failures.
- **Frozen minimum predictions:** `predictions/predictions_2026-12-28_minimum.json`.
  - Created 2026-12-28T10:05:27Z; sha256 starts `e0b6829e2f3e`.
  - Data checksums: heat1d `3261a05c326a…`, step_adv1d `a982ff5ae1b2…`.

| Task | D = 64 | 256 | 1,024 | 4,096 | 16,384 | Slope of log r* (theory) |
|---|---|---|---|---|---|---|
| heat1d r* | 13 | 20 | 21 | 22 | 22 | 0.08 (≈ 0, grows like log D) |
| heat1d e_reg(r*) | 2.6e-4 | 7.5e-6 | 3.0e-6 | 2.4e-6 | 2.2e-6 | |
| step_adv1d r* | 3 | 5 | 7 | 9 | 16 | 0.28 (0.5) |
| step_adv1d e_reg(r*) | 0.15 | 0.10 | 0.066 | 0.040 | 0.021 | |

- **Never tested:**
  - the CUDA path (bf16 autocast, `torch.compile`);
  - the PDEBench readers (no files downloaded; core only);
  - the μP coordinate check (**no script exists yet**);
  - Depth-μP (not used by minimum or core).
- **Minimum plan:** 1,320 runs, at most about 102 GPU-hours. The width block has 840 runs, depth 270 and μP 210. These are the proposal's per-run estimates, and PCA-Net is overcounted. Every run needs at most about 3.1 GB of GPU memory, so `--per-gpu 4`. On 2 GPUs that is about 2 days, on 4 GPUs about 1 day.

## Open decisions (ask the user; do not settle them alone)
1. **Training-length rule:** proposed, not yet answered. If a model's training error is still falling by more than 5% over its last 1,000 of 5,000 steps, double its steps. It matters because the heat baseline reaches about 2e-6, and undertrained linear decoders bias P2 towards "holds".
2. **Which slope P1 uses:** "the slope above" in P1's failure condition could mean the slope from the data (0.28 on step advection) or from theory (0.5). Get this settled, and recorded in a new dated predictions file, before P1 is read.
3. **Depth-block width:** it is a placeholder of 128 in `configs/sweeps/minimum.yaml`. After stage 1, propose the measured plateau widths to the user: `nwidth.diagnostics.hinge_plateau_ci` (hinge fit with a 90% bootstrap interval), checked against `plateau_by_noise`.
4. **Extra seeds:** 5 instead of 3, at the points that decide the results, once those are known.
5. **GPU count:** 2–4 A100 80 GB. Use what the user has; ask if unsure.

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
1. `python -m pytest -q`. It takes about 1 minute, and the tests run on CPU.
2. `python scripts/predict.py --verify predictions/predictions_2026-12-28_minimum.json`. It must print "same data" for both tasks. If it does not, stop and tell the user; never re-freeze predictions to make them match.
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
5. **μP coordinate check:** write `scripts/mup_check.py`. For widths 16–1024, take a few optimiser steps with `train.param: mup` and with `sp`. Use forward hooks to record the RMS of each layer's output. Under μP it should stay roughly flat in width; under SP the output layer grows. Do this for FNO and the transformer, add a test, and commit. If the check fails, tell the user before the μP block runs.

**Stage 1, after the user's OK:** the width and μP blocks.
```bash
python scripts/sweep.py configs/sweeps/minimum.yaml --blocks width,mup > $NW_ROOT/stage1.txt
tmux new -d -s runs "bash scripts/launch.sh $NW_ROOT/stage1.txt --gpus 0-1 --per-gpu 4 2>&1 | tee $NW_ROOT/stage1.out"
```
- Run long jobs in their own tmux session, as above, not as a background job of the Claude session, so they survive it.
- **Progress:** logs are in `$NW_ROOT/logs/stage1/` (one `worker<k>.log` per worker, plus `failed.txt`). Count finished runs with `find $NW_ROOT/runs/minimum -name DONE | wc -l`.
- **Interim results:** `python scripts/summarize.py minimum --predictions predictions/predictions_2026-12-28_minimum.json`, at any time.
- **Restarts:** relaunching the same manifest skips finished runs and resumes killed ones from `ckpt.pt`. Rerun the commands in `failed.txt` only after finding the cause.

**Stage 2, the depth block:**
1. Propose the depth-block widths from the stage-1 plateau fits.
2. Once the user agrees, edit `model_overrides` in `minimum.yaml` and commit.
3. Then:
   ```bash
   python scripts/sweep.py configs/sweeps/minimum.yaml --blocks depth > $NW_ROOT/stage2.txt
   ```
   Launch it the same way as stage 1.

**Analysis:** nothing for P1 and P3–P7 is written yet. Write `scripts/analyse.py` once the width block is done: w*(D) with its interval, compared with r*(D) (P1); training against validation error past w* (P3); effective rank (P4); depth gain (P5, P6); μP shift (P7). Agree the figures with the user.

## Code facts that are easy to get wrong
- **Run ids** are `task_model_w_L_D_lr_param_s<seed>_<hash of the config>`. They do not change when the code changes: if a code change alters results, delete the affected runs by their **full** folder names, then rerun. `summarize.py` counts only runs in the sweep's current YAML and leaves stale ones out.
- **Data** is cached in `$NW_ROOT/data/<task>_<hash of the task settings>.npz`. The generated tasks are rebuilt from `data_seed`, and `--verify` checks they match.
- **No per-direction whitening:** input PCA features (`svd.input_features`) and PCA-Net share one scale for inputs and one for outputs. Whitening each direction blew up the nearly empty ones, and whitening each output mode stalled PCA-Net training.
- **Parameter and FLOP counting on the meta device:** FNO's `torch.autocast` fails there. Patch it in scratch code only.
- **Core only:**
  - The 2D FNO at w1024 (2.42 B parameters, about 66 GB) needs an 80 GB A100 on its own. Run 2D jobs from a separate manifest with `--per-gpu 1`.
  - The PDEBench files go in `$NW_ROOT/pdebench/` under the names in `data/pdebench.py`. Check the readers on the real files first.
- **Tests:** add or update a test with every change, and run the full suite before committing.

## Git and privacy
- **The repo is public:** https://github.com/serrysibaee/nwidth-plateau.
- **Never commit:** data, runs, logs, model files, tokens, personal email addresses, or paths that contain user names.
- **Commit and push only when the user asks.** The exception is a new frozen predictions file, which must be committed before the runs it covers. Tell the user when you do that.
- **Frozen files:** the ones in `predictions/` were made before the repo existed, so their `git_commit` field is null. The first commit (`d12bd53`, 2026-12-28) is their timestamp.
