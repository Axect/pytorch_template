---
name: pytorch-train
description: >
  Guide for training PyTorch models using this template's config-driven pipeline.
  Use this skill whenever the user wants to: train a model, create experiment configs
  (run.yaml / opt.yaml / best.yaml), run hyperparameter optimization (HPO) with Optuna,
  extract best parameters from an HPO study, re-check top HPO trials on fresh seeds,
  evaluate a trained model on the held-out test split, set up a new experiment version,
  or scaffold a new model/data recipe. Triggers on: "train", "HPO", "optimize",
  "create config", "best params", "new experiment", "run training", "set up model",
  "preflight check", "HPO analysis", "hpo-finalize", "evaluate", "test loss".
allowed-tools: Bash, Write, Read, Glob, Grep, Edit
---

# pytorch-train

Train models through this template's full pipeline: config creation, HPO, fresh-seed finalization, best-param extraction, final training, and held-out test evaluation.

## Usage

```
/pytorch-train [phase] [options]
```

**Phases** (auto-detected from user intent if omitted):
- `full` — Complete pipeline (Phases 1-5)
- `config` — Create config files only (Phases 1-2)
- `hpo` — Run HPO (Phase 3, assumes configs exist)
- `extract` — Check HPO results, re-train the top trials on fresh seeds (`hpo-finalize`), and write best.yaml (Phase 4)
- `train` — Run final training with best.yaml and evaluate it on the test split (Phase 5)

---

## Phase 1: Gather Requirements

Before creating any files, confirm these with the user:

| Item | Example | Notes |
|------|---------|-------|
| Project name | `SolarFlux`, `WavePredict` | Used in `project:` field and directory names |
| Version | `v0.3`, `v1.32` | Determines config subdirectory |
| Model name | `fluxnet`, `wavenet`, `mlp` | File prefix and `net:` path |
| Task type | regression / classification | Determines criterion, metric direction |
| Model module path | `model.MLP`, `recipes.regression.model.MLP` | Importlib path for `net:` field |
| net_config | `{nodes: 64, layers: 4}` | Architecture hyperparameters |
| Data loader | existing `load_data()` or needs new one | Must return `(train, val, test)`; recipe scaffolding if needed |
| Device | `cuda:0` (default if available) | GPU index |

### Task Type Defaults

| Setting | Regression | Classification |
|---------|-----------|----------------|
| `criterion` | `torch.nn.MSELoss` | `torch.nn.CrossEntropyLoss` |
| `criterion_config` | `{}` | `{}` |
| `metric` (HPO) | `val_loss` (or `val_r2` with `direction: maximize`) | `val_loss` (or `val_accuracy` with `direction: maximize`) |
| `direction` (HPO) | `minimize` | `minimize` |
| `metrics` (logged val metrics) | `[mae, r2]` | `[accuracy]` |

---

## Pre-flight Check (Before HPO)

After creating configs, always run preflight before HPO:

```bash
python -m cli preflight configs/<DIR>/<model>_run.yaml --device cuda:0
```

Preflight runs 1 batch forward+backward and checks:
- Import paths and device availability
- Semantic validation (upper_bound >= total_steps, lr > 0, etc.)
- Model/optimizer/scheduler/criterion instantiation
- Data loading via the config's `data` field (prints train/val/test sizes; WARN if the data function returns no test split)
- Forward pass (output shape vs target shape)
- Backward pass (gradient NaN/Inf detection, grad norm)
- GPU memory estimate

Fix any FAIL/WARN issues before proceeding to HPO. Use `--json` for machine-readable output.

---

## Phase 2: Create Config Files

### Naming Convention (CRITICAL)

```
configs/<MAIN_CONTRIBUTION>_v<VERSION>/<MODEL_NAME>_{run,opt,best}.yaml
```

Examples:
- `configs/SolarFlux_v0.3/fluxnet_run.yaml`
- `configs/SolarFlux_v0.3/fluxnet_opt.yaml`
- `configs/SolarFlux_v0.3/fluxnet_best.yaml`

The `project:` field follows: `<PROJECT>_v<VERSION>_<MODEL>` (e.g., `SolarFlux_v0.3_FluxNet`).

### 2a: run.yaml (HPO Base Config)

Key rules (template default optimizer: `torch.optim.AdamW` + `torch.optim.lr_scheduler.CosineAnnealingLR`):
- `optimizer_config: {lr: 1.e-2, weight_decay: 1.e-2}`; `scheduler_config: {T_max: <epochs>, eta_min: 1.e-6}`. `T_max` MUST equal `epochs` in every config (preflight checks it).
- `epochs` — with cosine, the schedule is compressed into `epochs`, so HPO at short epochs does not follow the final schedule. Prefer HPO at the final epoch count when affordable (the template comparison used 50 HPO epochs = final epochs); if the budget forces fewer HPO epochs, set `T_max` to the HPO epochs and confirm the pick with `hpo-finalize` at full length.
- `seeds: [42]` — Single seed during HPO for speed (use 2+ seeds if you want `seed_aggregate: mean_std`).
- `eta_min` — tuned by HPO.
- If the user chooses SPlus + ExpHyperbolicLR instead: `epochs: 10` for HPO, `scheduler_config.total_steps: 150` fixed at full-training scale (NOT synced to HPO epochs), `upper_bound: 300`–`400` (>= total_steps, fixed), `min_lr` tuned; see "Domain Knowledge" below.
- `data: <module.load_data>` — Data loader function path (default: `util.load_data`). It must return `(train, val, test)`; val drives early stopping, pruning, and HPO selection, test is only for `evaluate` / `hpo-finalize`. If the user's loader returns `(train, val)`, tell them to add a test split.
- `metrics: [mae, r2]` (regression) or `[accuracy]` (classification) — logged every epoch as `val_<name>`; logging only, not part of the config hash.
- `training_config.restore_best_weights` — leave `false` for HPO (`objective: best` enables the best-epoch restore by itself); optional `true` in best.yaml to save the best epoch by `monitor` (lowest `val_loss` by default) as `model.pt`.

Read `references/config_templates.md` for full annotated templates.

### 2b: opt.yaml (HPO Search Config)

Key rules (template default AdamW + cosine):
- **AdamW lr range: `[1.e-4, 1.e-1]` (log)**, `eta_min` `[1.e-7, 1.e-4]` (log). The template best trials used `lr` ≈ 0.01.
- **HPO targets**: `lr`, `eta_min`, `layers`, optionally `nodes` (template searches `{32, 64, 128}`). Never search `T_max` (= epochs).
- For SPlus + ExpHyperbolicLR instead: **SPlus lr range `[1.e-3, 1.e+0]` (log)**, or `[1.e-2, 1.e+0]` for MLPs like the template's — SPlus has internal eigenvalue-based scaling, so NEVER use standard ranges like `[1e-5, 1e-2]`; tune `min_lr`; keep `upper_bound` and `total_steps` fixed.
- `trials: 50` default (adjust 30-100 based on search space size).
- Sampler: `optuna.samplers.TPESampler` with `kwargs: {multivariate: true, group: true, constant_liar: true}` (template default).
- Objective: `metric` is `val_loss` or `val_<name>` of a metric in run.yaml `metrics:`; `direction` must match it (`maximize` for `val_r2` / `val_accuracy`, else `run()` raises `ValueError`). `seed_aggregate`: `mean` (default), `mean_std` (mean + one std towards the worse side) or `worst`. With 2+ HPO seeds, prefer `mean_std` when seed variance matters: in the template HPO a trial at 0.005 (rank 3, 2 seeds) gave 0.0275 ± 0.040 on 3 fresh seeds. With one HPO seed all three are identical.
- If run.yaml sets `monitor: val_<name>` (early stopping), its `early_stopping_config.mode` (and `checkpoint_config.mode` if `checkpoint_config.monitor` is that metric) must match the metric's direction, or config loading fails.
- Pruner: `pruner.PFLPruner` with `n_startup_trials: 10`, `n_warmup_epochs: 5` (a hard minimum; 2–3 for a 10-epoch HPO), `top_k: 10`, `rank_rho_min: 0.8`. A trial is pruned only when it is worse than every top-k trial at the same epoch of the same seed, and only at epochs where, over at least `min_rank_trials` (5) completed trials, the Spearman correlation between that epoch's value and the final value is at least `rank_rho_min`. Do not size the warmup as 30% of epochs; the rank check decides when pruning is reliable (on real studies the ranking settled anywhere from epoch 2 to 10+). Leave `target_epoch` unset (it only sets the horizon of the reported `predicted_final_loss`, which is not used for pruning). With few trials (about 15), avoid small `n_startup_trials` / `top_k` such as 5 / 3. Use `objective: best` in the optimize config when early stopping is enabled.

### 2c: best.yaml (After HPO)

Created in Phase 4. Transformations from run.yaml:
- `epochs` → full training count (task-dependent)
- `scheduler_config.T_max` → match new epochs (AdamW + cosine); for ExpHyperbolicLR, `total_steps` → match new epochs (e.g., 150)
- `seeds` → expand to multi-seed list (e.g., `[58, 89, 231, 928, 814]`)
- HPO-found params filled in from the trial selected by `hpo-finalize` (fall back to `study.best_trial` only if finalization was skipped)
- `project:` field updated (remove `_Opt` suffix if present)

---

## Phase 3: Run HPO

### Command

```bash
python -m cli train configs/<DIR>/<model>_run.yaml \
  --optimize-config configs/<DIR>/<model>_opt.yaml \
  --device cuda:0
```

### Long-running tasks: use pueue

```bash
pueue group add <PROJECT_NAME>
pueue add -g <PROJECT_NAME> -- bash -c \
  "cd $(pwd) && .venv/bin/python -m cli train configs/<DIR>/<model>_run.yaml \
   --optimize-config configs/<DIR>/<model>_opt.yaml --device cuda:0"
```

### Monitor

```bash
pueue status -g <PROJECT_NAME>
pueue log -g <PROJECT_NAME>
```

---

## Phase 4: Extract Best Parameters

Read `references/hpo_extraction.md` for the full extraction procedure.

Summary:
1. Run `hpo-report` (below); fix boundary warnings and read the caveats before trusting the best trial
2. Run `hpo-finalize` to re-train the top-k trials on fresh seeds and select one on validation
3. Load the selected trial's params from `<PROJECT>_Opt.db` (trial number = `selected_trial` in the finalize report)
4. Map flattened param names back to YAML structure
5. Copy run.yaml → best.yaml with overrides
6. Update epochs, total_steps, seeds

### Quick analysis with hpo-report

```bash
# Auto-detects DB and study if only one exists
python -m cli hpo-report

# Explicit
python -m cli hpo-report --db <PROJECT>_Opt.db --study-name <STUDY_NAME>

# With boundary check (warns if best param is at search space edge)
python -m cli hpo-report --db <PROJECT>_Opt.db --opt-config configs/<DIR>/<model>_opt.yaml

# JSON output for agent parsing
python -m cli hpo-report --json
```

The report includes:
- Completion stats (completed/pruned/failed)
- Best trial details (value, params, group_name)
- Parameter importance (fANOVA-based; needs scikit-learn, otherwise a caveat shows the error)
- Boundary warnings (suggests widening search space; the 5% margin is measured in log space for `log: true` parameters)
- Top-K trials comparison table, with each trial's seed standard deviation (`n/a` for single-seed HPO)
- Caveats (`notes` in JSON): importance unstable with fewer than 30 completed trials; best vs runner-up gap below 2 standard errors; the best value is optimistic

### Fresh-seed finalization with hpo-finalize

The study's best value is the best over many noisy trials on the same seeds and the same validation split, so it is optimistic (winner's curse), and the winner may just be the luckiest trial. Before writing best.yaml, re-check the top trials:

```bash
python -m cli hpo-finalize configs/<DIR>/<model>_run.yaml configs/<DIR>/<model>_opt.yaml \
  --top-k 3 --n-seeds 5 --device cuda:0

# K-fold cross-validation over train+val for the selection score (small datasets)
python -m cli hpo-finalize configs/<DIR>/<model>_run.yaml configs/<DIR>/<model>_opt.yaml \
  --top-k 3 --cv-folds 5 --device cuda:0

# JSON for agent parsing
python -m cli hpo-finalize configs/<DIR>/<model>_run.yaml configs/<DIR>/<model>_opt.yaml --json
```

- Re-trains the top-k COMPLETE trials (best first in the study direction) with seeds disjoint from the HPO seeds (deterministic from the optimize config's `seed`; `--seeds a,b,c` to set them, overlap with run.yaml seeds is an error) into project `<PROJECT>_Final`, group `<group>[t<trial>]` (with `--cv-folds K`: `<group>[t<trial>][cv<f>]`, fold `f` trained on the other folds with fresh seed `f`; `--n-seeds` is ignored).
- Scores each candidate on validation with the study's `metric`, `direction` and `seed_aggregate` (`val_score`), selects the best and marks it with `*`; use `selected_trial` for best.yaml.
- Reports per candidate: HPO value, val mean ± std, `val_score`, `optimism` (sign-normalized; > 0 = the HPO value was optimistic) and the worst-seed spread `|worst − median| / |median|` (`UNSTABLE` above 1). If the selected candidate is `unstable`, tell the user and suggest `seed_aggregate: mean_std` or `worst`.
- Evaluates **only the selected trial** on the test split (`selected_test`, mean ± 95% CI; `null` if the loader returns only train/val). Candidates have no test entry.
- Writes `runs/<PROJECT>_Final/finalize_<STUDY_NAME>.json`. Re-running skips completed seeds.
- This is real training (top_k × n_seeds, or top_k × K folds, runs of run.yaml length); queue it with pueue like Phase 3.

Never compare candidates by test results; select on val, report the selected trial's test.

---

## Phase 5: Final Training

```bash
python -m cli train configs/<DIR>/<model>_best.yaml --device cuda:0
```

For long training, use pueue (same pattern as Phase 3).

After training completes, verify and report:
```bash
ls runs/<PROJECT>/                    # Check run directories
python -m cli analyze --project <PROJECT>  # One seed: val loss + metrics
python -m cli evaluate --project <PROJECT> --group <GROUP> --split test       # All seeds, held-out test
python -m cli evaluate --project <PROJECT> --group <GROUP> --split test --json
```

`evaluate` uses the group's `config.yaml` (criterion, `metrics`, data function), evaluates every seed's `model.pt`, and reports per-seed values plus `mean ± std` and the 95% t-interval half-width (`summary.<key>.ci95` in JSON). A seed without `model.pt` counts as `inf`. Report this test number, not the HPO value or the validation loss. Evaluate the test split once, for the already-selected configuration.

---

## Domain Knowledge: Template Default AdamW + Cosine

The template default is AdamW (`lr: 1e-2`, `weight_decay: 1e-2`) + `CosineAnnealingLR` (`T_max` = `epochs`, `eta_min: 1e-6`). It replaced SPlus + ExpHyperbolicLR after an equal-budget comparison on the template regression task (2 replicate studies per arm, 40 trials × 50 epochs, HPO seeds `[89, 231]`, `hpo-finalize` top-3 on the same 5 fresh seeds): AdamW reached the data's noise floor (0.0025) in both replicates (test MSE 0.00285 ± 0.00005 and 0.00281 ± 0.00003, R² 0.995) with about 30× smaller seed spread than SPlus (test MSE 0.00407 ± 0.00079 and 0.00631 ± 0.00123, R² 0.993 / 0.989). This holds for that small MLP task; for other models compare both on the user's task before claiming either is better. SPlus + ExpHyperbolicLR remain fully supported (`OptimizerModeCallback` handles SPlus).

**Never silently switch a user's optimizer.** If an existing project uses SPlus, keep it unless the user asks; mention the comparison and offer a side-by-side HPO + `hpo-finalize` with the same fresh seeds.

## Domain Knowledge: SPlus + HyperbolicLR/ExpHyperbolicLR (alternative)

### Why lr range is [1e-3, 1e+0] for SPlus

SPlus uses eigenvalue-based internal scaling. The nominal lr (what you set in config) is divided by an estimated spectral norm, making the effective step size much smaller. Standard lr ranges like [1e-5, 1e-2] result in extremely slow convergence with SPlus.

### Why total_steps != epochs in HPO

ExpHyperbolicLR / HyperbolicLR is **epoch-insensitive**: the learning rate curve shape is controlled by the `upper_bound / total_steps` ratio. Setting `total_steps=150` with `epochs=10` means you only traverse the first 10 steps of a 150-step schedule. This produces a reliable training signal for HPO because:
1. The lr trajectory is identical to full training (just truncated).
2. Relative ordering of trials is preserved even with short training.
3. After HPO, switching to `epochs=150` gives the full schedule without retuning.

### Parameter Reference

| pytorch_scheduler param | Equivalent in local projects | Description |
|------------------------|------------------------------|-------------|
| `total_steps` | `max_iter` | Total number of scheduler steps |
| `min_lr` | `infimum_lr` | Lower bound of learning rate |
| `upper_bound` | `upper_bound` | Hyperbolic curve parameter (must be >= total_steps) |

### Recommended Defaults

| Parameter (SPlus + ExpHyperbolicLR) | HPO run.yaml | Final best.yaml |
|-----------|-------------|-----------------|
| `epochs` | 10 (up to 30) | 150 (task-dependent) |
| `total_steps` | 150 | 150 (= epochs) |
| `upper_bound` | 300–400 | same |
| `min_lr` | 1.e-6 (HPO tunes this) | from HPO result |
| SPlus `lr` | 1.e-1 (HPO tunes this; 0.3 worked for the template MLP) | from HPO result |

---

## Training Diagnostics

Two callbacks are always active during training:

**GradientMonitorCallback** — Computes gradient L2 norm per step. Logs `max_grad_norm` per epoch to W&B. Warns if gradient norm exceeds 10,000 (potential exploding gradients).

**OverfitDetectionCallback** — Tracks train/val loss per epoch. After 5 warmup epochs, checks for sustained divergence (train_loss decreasing while val_loss increasing over 5 consecutive epochs). Logs `overfit_gap_ratio` to W&B when detected. Warning only — does not stop training.

Both are logged to W&B automatically. Check the W&B dashboard for `max_grad_norm` and `overfit_gap_ratio` metrics.

---

## Edge Cases

### Other Optimizers (Adam, SGD, ScheduleFree, etc.)

- lr search range: start from the AdamW range `[1.e-4, 1.e-1]` (log) for Adam-type optimizers; SGD usually needs larger values
- `OptimizerModeCallback` is only needed for optimizers with `train()`/`eval()` modes (SPlus, ScheduleFree); it is a no-op otherwise
- With `CosineAnnealingLR`, keep `T_max` = epochs; tune `eta_min`
- Short HPO epochs work best with epoch-insensitive schedules (ExpHyperbolicLR); with cosine prefer full-length HPO

### Adding a New Model to Existing Version

1. Read existing configs in `configs/<DIR>/` to infer naming pattern
2. Create new `<new_model>_run.yaml` and `<new_model>_opt.yaml`
3. Reuse the same project name prefix and version

### Re-running HPO with Different Search Space

1. Edit only `<model>_opt.yaml`
2. Change `study_name` to avoid conflicts with previous study
3. Previous Optuna DB is preserved (multiple studies can coexist)

### Recipe Scaffolding (New Model + Data)

If the user needs a new model or data loader:

```
recipes/<task_name>/
├── __init__.py
├── config.yaml      # Standalone config for quick testing
├── model.py         # Model class with __init__(hparams, device)
└── data.py          # load_data() returning (train_dataset, val_dataset, test_dataset)
```

Model must follow the signature: `__init__(self, hparams: dict, device: str)`.
Data loader must return `(train_dataset, val_dataset, test_dataset)` as PyTorch Dataset objects (`(train, val)` still runs, but leaves no held-out test split). Use the dataset's official test set if it has one; otherwise split with `random_split(ds, [train, val, test], generator=...)`.

---

## Validation Checklist

Before running training, verify:
- [ ] `python -m cli validate <run.yaml>` passes
- [ ] `python -m cli preview <run.yaml>` shows correct architecture
- [ ] `python -m cli preflight <run.yaml>` all checks pass
- [ ] Cosine: `T_max == epochs` in scheduler_config (hyperbolic: `upper_bound >= total_steps`)
- [ ] lr range matches the optimizer: AdamW `[1e-4, 1e-1]`; SPlus `[1e-3, 1e+0]`
- [ ] `project:` field matches directory naming convention
- [ ] Config directory exists: `configs/<DIR>/`
- [ ] After HPO: `python -m cli hpo-report` shows no boundary warnings
- [ ] After HPO: `python -m cli hpo-finalize` run; best.yaml uses its `selected_trial`
- [ ] After final training: `python -m cli evaluate --split test` reported (mean ± 95% CI)
