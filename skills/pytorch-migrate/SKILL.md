---
name: pytorch-migrate
description: >
  Migrate an existing project that uses pytorch_template to the latest version.
  Use this skill when the user says: "update template", "migrate", "upgrade",
  "apply latest changes", "sync with template", "update pytorch_template",
  or when the user's project is missing new features (preflight, hpo-report,
  data field, diagnostic callbacks, test split, evaluate, hpo-finalize).
allowed-tools: Bash, Write, Read, Glob, Grep, Edit
---

# pytorch-migrate

Detect the current version of a pytorch_template-based project and apply all necessary migrations to bring it up to date.

## Usage

```
/pytorch-migrate [project_path]
```

If `project_path` is omitted, uses the current working directory.

---

## Step 0: Clone the Template

Clone the latest template into a temporary directory. All code references during migration come from this clone — never from embedded snippets.

```bash
TEMPLATE_DIR=$(mktemp -d)
git clone --depth 1 https://github.com/Axect/pytorch_template.git "$TEMPLATE_DIR"
```

Use `$TEMPLATE_DIR` as the source of truth for all file contents throughout the migration. After migration is complete, clean up:

```bash
rm -rf "$TEMPLATE_DIR"
```

---

## Step 1: Detect Current Version

Read the project's files and determine which version it's based on by checking for feature markers.

Run these checks **in order** — the first missing feature determines the starting migration point:

| Check | How to detect | Version if MISSING |
|-------|---------------|-------------------|
| `config.py` has `RunConfig` dataclass | `class RunConfig` exists | Pre-template (not migratable) |
| `callbacks.py` exists | File exists | v0 (monolithic, pre-callback refactor) |
| `pruner.py` has `PFLPruner` | `class PFLPruner` in pruner.py | v1 (pre-PFL pruner, before 2024-12) |
| `callbacks.py` has `OptimizerModeCallback` | Class exists | v1 (pre-M1, missing optimizer mode toggle) |
| `callbacks.py` has `LossPredictionCallback` | Class exists | v1 (pre-M1, missing loss prediction) |
| `callbacks.py` has `NaNDetectionCallback` | Class exists | v2 (pre-NaN detection, before 2024-09) |
| `callbacks.py` has `CheckpointCallback` | Class exists | v3 (pre-checkpoint, before 2025-04) |
| `config.py` has `data` field in RunConfig | `data: str` in RunConfig | v4 (pre-data-decoupling) |
| `callbacks.py` has `GradientMonitorCallback` | Class exists | v5 (pre-diagnostics) |
| `cli.py` has `preflight` command | `def preflight` exists | v5 (pre-preflight) |
| `cli.py` has `hpo_report` command | `def hpo_report` exists | v5 (pre-hpo-report) |
| `callbacks.py` has `CSVLoggingCallback` | Class exists | v6 (pre-dual-logging) |
| `config.py` has `logging` or `wandb` field in RunConfig | `logging: str` or `wandb: bool` in RunConfig | v6 (pre-dual-logging) |
| `provenance.py` exists | File exists | v6 (pre-provenance) |
| `cli.py` has `update_skills` command | `def update_skills` exists | v7 (pre-TUI-tabs) |
| `tools/monitor/src/hpo/mod.rs` exists | File exists | v7 (pre-HPO-monitor) |
| `config.py` has `wandb: bool` field in RunConfig | `wandb: bool` in RunConfig | v8 (pre-wandb-toggle) |
| `checkpoint.py` has `find_resume_checkpoint` | `def find_resume_checkpoint` exists | v9 (pre-resume) |
| `util.py` has `start_epoch` parameter on `Trainer.train` | `start_epoch` literal in util.py | v9 (pre-resume) |
| `pruner.py` has `discard_trial` | `def discard_trial` exists | v11 (pre-correctness-fixes) |
| `checkpoint.py` has `atomic_torch_save` | `def atomic_torch_save` exists | v11 (pre-correctness-fixes) |
| `config.py` has `SUPPORTED_MONITORS` or `monitor_mode` | either literal (M15 replaced `SUPPORTED_MONITORS` by `def monitor_mode`) | v11 (pre-correctness-fixes) |
| `pruner.py` has `sync_with_study` | `def sync_with_study` exists | v12 (pre-pruner-persistence) |
| `callbacks.py` has `step_offset` | `step_offset` literal in `PrunerCallback` | v12 (pre-pruner-persistence) |
| `config.py` has `TrainingConfig` | `class TrainingConfig` exists | v13 (pre-training-options) |
| `util.py` has `FastTensorLoader` | `class FastTensorLoader` exists | v13 (pre-training-options) |
| `config.py` has `load_splits` | `def load_splits` exists | v14 (pre-evaluation-methodology) |
| `util.py` has `finalize_study` | `def finalize_study` exists | v14 (pre-evaluation-methodology) |
| `callbacks.py` has `BestWeightsCallback` | `class BestWeightsCallback` exists | v14 (pre-evaluation-methodology) |
| `pruner.py` has `rank_reliability` | `def rank_reliability` exists | v14 (pre-evaluation-methodology) |
| `metrics.py` has `greater_is_better` | `greater_is_better` literal | v15 (pre-metric-objectives) |
| `util.py` has `aggregate_seeds` | `def aggregate_seeds` exists | v15 (pre-metric-objectives) |
| `config.py` has `TrialSeededSampler` | `class TrialSeededSampler` exists | v15 (pre-per-trial sampler seeds) |
| All checks pass | — | Current (up to date) |

```bash
# Quick detection script
grep -c "class PFLPruner" pruner.py 2>/dev/null || echo "0"
grep -c "class OptimizerModeCallback" callbacks.py 2>/dev/null || echo "0"
grep -c "class LossPredictionCallback" callbacks.py 2>/dev/null || echo "0"
grep -c "class NaNDetectionCallback" callbacks.py 2>/dev/null || echo "0"
grep -c "class CheckpointCallback" callbacks.py 2>/dev/null || echo "0"
grep -c "data: str" config.py 2>/dev/null || echo "0"
grep -c "class GradientMonitorCallback" callbacks.py 2>/dev/null || echo "0"
grep -c "def preflight" cli.py 2>/dev/null || echo "0"
grep -c "def hpo_report" cli.py 2>/dev/null || echo "0"
grep -c "class CSVLoggingCallback" callbacks.py 2>/dev/null || echo "0"
grep -c "logging: str" config.py 2>/dev/null || echo "0"
test -f provenance.py && echo "1" || echo "0"
grep -c "def update_skills" cli.py 2>/dev/null || echo "0"
test -f tools/monitor/src/hpo/mod.rs && echo "1" || echo "0"
grep -c "wandb: bool" config.py 2>/dev/null || echo "0"
grep -c "def find_resume_checkpoint" checkpoint.py 2>/dev/null || echo "0"
grep -c "start_epoch" util.py 2>/dev/null || echo "0"
grep -c "def discard_trial" pruner.py 2>/dev/null || echo "0"
grep -c "def atomic_torch_save" checkpoint.py 2>/dev/null || echo "0"
grep -c "SUPPORTED_MONITORS\|def monitor_mode" config.py 2>/dev/null || echo "0"
grep -c "def sync_with_study" pruner.py 2>/dev/null || echo "0"
grep -c "step_offset" callbacks.py 2>/dev/null || echo "0"
grep -c "class TrainingConfig" config.py 2>/dev/null || echo "0"
grep -c "class FastTensorLoader" util.py 2>/dev/null || echo "0"
grep -c "def load_splits" config.py 2>/dev/null || echo "0"
grep -c "def finalize_study" util.py 2>/dev/null || echo "0"
grep -c "class BestWeightsCallback" callbacks.py 2>/dev/null || echo "0"
grep -c "def rank_reliability" pruner.py 2>/dev/null || echo "0"
grep -c "greater_is_better" metrics.py 2>/dev/null || echo "0"
grep -c "def aggregate_seeds" util.py 2>/dev/null || echo "0"
grep -c "class TrialSeededSampler" config.py 2>/dev/null || echo "0"
```

---

## Step 2: Apply Migrations

Apply only the migrations that are needed, in order. Each migration is independent and idempotent.

Read `references/migrations.md` for the structural migration guide. Each migration describes WHICH files, classes, and methods to copy from `$TEMPLATE_DIR` and HOW to wire them into the user's project. Read the actual source files from `$TEMPLATE_DIR` to get the current code.

### Migration Summary

| Migration | From | Changes |
|-----------|------|---------|
| M1: PFL Pruner + Core Callbacks | v1→v2 | Add `pruner.py`, `OptimizerModeCallback`, `LossPredictionCallback`, update `optimize_template.yaml` |
| M2: NaN Detection + Checkpoint | v2→v3 | Add NaN/Checkpoint callbacks, add `CheckpointConfig` to `config.py` |
| M3: Modular CLI | v3→v4 | Add `cli.py` with typer, refactor `main.py` |
| M4: Data Decoupling | v4→v5 | Add `data` field to `RunConfig`, add `load_data()` method, update CLI |
| M5: Diagnostics + Preflight + HPO Report | v5→v6 | Add callbacks, CLI commands, `validate_semantics()` |
| M6: Dual Logging + TUI Monitor + Provenance | v6→v7 | Add `CSVLoggingCallback`, `TUILoggingCallback`, `LatestModelCallback`, `provenance.py`, `logging` field, `doctor`/`monitor` CLI |
| M7: TUI Monitor Tabs + CLI Enhancements | v7→v8 | TUI monitor dynamic column tabs, `monitor --list`, agent-aware `update-skills` CLI command |
| M8: HPO TUI Monitor | v8→v9 | Add HPO mode to Rust monitor, `--hpo` CLI flag, `rusqlite` dependency |
| M9: wandb Toggle + Dynamic CSV Columns | v9→v10 | Replace `logging: str` with `wandb: bool`, TUI always active, wandb on/off, CSV columns appear dynamically when data first becomes available |
| M10: Resume from `latest_model.pt` | v10→v11 | `LatestModelCallback` now writes a full training-state checkpoint; `Trainer.train` accepts `start_epoch`; `run()` honors `resume=True`; `--resume` CLI flag |
| M11: Training Correctness Fixes | v11→v12 | Numeric checkpoint cleanup, CSV history kept on resume, pruned trials excluded from PFL stats, sign-safe early stopping, real exceptions re-raised (`catch=(RuntimeError,)` in HPO), NaN/Inf guard before `backward`, non-finite epochs never checkpointed, sampler seed forwarded + `monitor`/`metric` validation, atomic checkpoint writes |
| M12: HPO Pruner Persistence + Optuna Reporting + Objective | v12→v13 | PFL state rebuilt from study storage (`sync_with_study`), `trial.report` every epoch (step = seed_idx·epochs + epoch), native `optuna.pruners.*` support, `target_epoch` defaults to `epochs`, `predict_final_loss` at t = epochs−1, `objective: final|best`, `total_steps` vs `epochs` warning |
| M13: Training Options + Fast Data Path | v13→v14 | `TrainingConfig` (grad clipping, accumulation, bf16/fp16 AMP + checkpointed GradScaler, no-decay groups, compile, workers/pinning, deterministic), hash-compatible; device-side grad norms (1 sync/epoch); `FastTensorLoader` + `build_dataloaders` |
| M14: Evaluation Methodology | v14→v15 | Least-squares tail fit in `predict_final_loss` (reporting only); new `PFLPruner` rule: same-epoch, same-seed comparison with the top-k, gated by a Spearman rank check (`rank_rho_min`, `min_rank_trials`, `rank_reliability`, `pruner.spearman`); `(train, val, test)` splits + `RunConfig.load_splits()`; `evaluate` / `hpo-finalize` CLI (`evaluate_model`, `summarize`, `evaluate_group`, `finalize_study`); `restore_best_weights` + `BestWeightsCallback`; `metrics:` field logged as `val_<name>` (+ `accuracy`); TPE multivariate/group/constant_liar, PFL `n_warmup_epochs: 5`, `rank_rho_min: 0.8`; template SPlus `lr: 0.3`, fixed `upper_bound: 400` (no longer searched), `lr` search `[1e-2, 1.0]`; scikit-learn dependency; `hpo-report` seed std + caveats + log-space boundary margin; `--json` via `typer.echo` |
| M15: Metric objectives, seed-robust selection, CV finalize | v15→current | `Metric.greater_is_better`, `MetricRegistry.monitor_mode`, `metrics.monitor_value`; `monitor` / `checkpoint_config.monitor` / HPO `metric` may be `val_<name>` with direction checks (`SUPPORTED_MONITORS` removed, `RunConfig.monitor_mode`); monitor-aware early stopping, `best.pt`, `BestWeightsCallback`; `PFLPruner` for `maximize` via `PrunerCallback(monitor, maximize)`; `run(metric, direction, seed_aggregate)` + `OptimizeConfig.run_kwargs()`; `SeedManifest.get_values` replaces `get_mean`; `seed_aggregate: mean \| mean_std \| worst` (`aggregate_seeds`); `hpo-finalize`: `val_score`, sign-normalized `optimism`, `seed_spread`/`unstable`, test only for the selected trial, `--cv-folds K`; template optimizer unchanged (SPlus + ExpHyperbolicLR), AdamW + cosine documented as an alternative |

---

## Step 3: Migrate User's Config Files

After updating the template code, scan for existing YAML configs and update them:

```bash
# Find all run configs
find configs/ -name "*.yaml" -type f 2>/dev/null
```

For each YAML config file:

### Add `data` field (M4+)

If the config lacks a `data:` field, add it after `criterion_config:`:

```yaml
data: util.load_data  # Default — change to your project's data loader
```

**Important:** If the project has a custom `load_data()` in `util.py`, the user should either:
1. Keep `data: util.load_data` (works as-is)
2. Move their data loader to a dedicated module and use that path

### Return a test split (M14+)

If the project's data function returns `(train, val)`, tell the user to return `(train, val, test)`. Do not rewrite their loader yourself unless asked; show the template pattern from `$TEMPLATE_DIR/util.py` (`test_ratio=0.1`, `random_split` into three parts with the same generator, which leaves the train subset unchanged). `preflight` WARNs until a test split exists.

### Optional fields (M14+)

- Run configs: `metrics: [mae, r2]` (regression) or `[accuracy]` (classification); `training_config.restore_best_weights: true` if the user wants `model.pt` from the best epoch. Both keep the config hash.
- Optimize configs: TPE `kwargs: {multivariate: true, group: true, constant_liar: true}` and PFL `rank_rho_min: 0.8` with a small `n_warmup_epochs` (5, or 2–3 for 10-epoch HPO; no longer about 30% of `epochs`), for new studies only.

### Monitors and objectives (M15+)

- Configs with early stopping enabled must have `early_stopping_config.mode` matching the monitor's direction, and `checkpoint_config.mode` must match `checkpoint_config.monitor` (`min` for `val_loss`). Fix contradicting modes; they now fail to load.
- To optimize a metric, the optimize config needs `metric: val_<name>` and the matching `direction`, and the run config must list the metric in `metrics:`. Optional `seed_aggregate: mean_std` or `worst` for 2+ seeds per trial.
- Custom `Metric` subclasses that should be maximized need `greater_is_better = True`.
- The template default stays SPlus + ExpHyperbolicLR; AdamW + `CosineAnnealingLR` is documented as an alternative for fixed-horizon runs. **Never change a user's optimizer or scheduler silently**: keep the project's configs as they are, and switch (optimizer, scheduler, `T_max` = `epochs`, and the matching search space together) only if the user asks.

### Verify config compatibility

After migration, run:
```bash
python -m cli preflight <config_path> --device cpu
```

---

## Step 4: Update Dependencies

Check if new dependencies are needed:

```bash
# Required since v3 (CLI refactor)
pip show typer rich beaupy 2>/dev/null || echo "Need: uv pip install typer rich beaupy"

# Required since v1 (template inception)
pip show pytorch-optimizer pytorch-scheduler 2>/dev/null || echo "Need: uv pip install pytorch-optimizer pytorch-scheduler"

# Required since v14 (Optuna fANOVA importance in hpo-report)
pip show scikit-learn 2>/dev/null || echo "Need: uv pip install scikit-learn"
```

---

## Step 5: Verify

```bash
# Run tests
pytest tests/ -x -q

# Run preflight on existing configs
python -m cli preflight <config> --device cpu

# Check system health
python -m cli doctor
```

---

## Important Notes

- **Never overwrite user's custom `load_data()`** in util.py. The data decoupling migration adds the `data` field to RunConfig but preserves the existing function. M14 only asks the user to add a test split to it.
- **Fix 2-tuple unpacking after M14.** Code that does `train, val = load_data()` or `config.load_data()` breaks once the loader returns three items; switch it to `train, val, _ = config.load_splits()`.
- **Never overwrite user's custom callbacks.** Add new callbacks alongside existing ones.
- **Preserve user's custom model code.** Migrations only touch template infrastructure files.
- **Back up first.** Recommend `git stash` or `git commit` before migrating.
- **Config files need the `data` field** to use the new pluggable data loading. But if omitted, the default `util.load_data` is used automatically (backward compatible).
