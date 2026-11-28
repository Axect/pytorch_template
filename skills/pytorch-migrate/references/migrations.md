# Migration Reference

Detailed steps for each migration. Apply in order, skip migrations that are already present.

The template was cloned into `$TEMPLATE_DIR` in Step 0. All source files and YAML configs referenced below exist there. Read them before editing the user's project files.

---

## M1: PFL Pruner (v1 → v2)

**Detect:** `grep -c "class PFLPruner" pruner.py` returns 0

### pruner.py

**Action:** Create from `$TEMPLATE_DIR/pruner.py`

Key components:
- `Trial` (dataclass) — holds per-trial intermediate state: `trial_id`, `current_epoch`, `seed_values` dict; method `add_value(seed, value)`
- `BasePruner` — Optuna-like pruner base class; methods `register_trial(trial_id)`, `complete_trial(trial_id)`, `report(trial_id, seed, epoch, value)`, `should_prune()`, abstract `_should_prune_trial(trial)`
- `PFLPruner(BasePruner)` — predicted-final-loss pruner; constructor params `n_startup_trials`, `n_warmup_epochs`, `top_k`, `target_epoch`; maintains `top_pairs` list; overrides `complete_trial` and `_should_prune_trial`

### callbacks.py

**Action:** Modify existing file

Changes needed:
- Add `OptimizerModeCallback` class (priority=10) before `EarlyStoppingCallback`; copy from `$TEMPLATE_DIR/callbacks.py` — search for `class OptimizerModeCallback`; hook `on_train_epoch_begin` calls `trainer.optimizer.train()` if the optimizer has a callable `train` method (needed for SPlus, ScheduleFree); hook `on_val_begin` calls `trainer.optimizer.eval()` similarly
- Add `LossPredictionCallback` class (priority=70) after `EarlyStoppingCallback`; copy from `$TEMPLATE_DIR/callbacks.py` — search for `class LossPredictionCallback`; constructor param `max_epochs: int`; hook `on_val_end` appends val_loss to history, calls `predict_final_loss(self.val_losses, self.max_epochs)` after epoch 10, writes result to `trainer._loss_prediction`
- Add `PrunerCallback` class (priority=85) after `WandbLoggingCallback`
- Copy from `$TEMPLATE_DIR/callbacks.py` — search for `class PrunerCallback`
- Constructor: `__init__(self, pruner, trial, seed)`
- Hook: `on_val_end` — calls `pruner.report(...)` then raises `optuna.TrialPruned` if `pruner.should_prune()` returns True

### util.py

**Action:** Modify existing file

Changes needed:
- Copy `predict_final_loss(losses, max_epochs)` function from `$TEMPLATE_DIR/util.py` (placed before the `Trainer` class)
- Add imports: `OptimizerModeCallback`, `LossPredictionCallback`, `PrunerCallback` from `callbacks`
- In `run()` callbacks list: insert `OptimizerModeCallback()` as the FIRST callback (it must run before all others to toggle optimizer train/eval mode)
- In `run()` callbacks list: insert `LossPredictionCallback(run_config.epochs)` after `NaNDetectionCallback()`
- In `run()`: call `pruner.register_trial(trial.number)` at the start if pruner is not None
- In `run()`: append `PrunerCallback(pruner, trial, seed)` to callbacks list when pruner is not None
- In `run()` finally block: call `pruner.complete_trial(trial.number)` once after all seeds finish

### config.py

**Action:** Modify existing file

Changes needed:
- Add `pruner: dict` field (default empty dict) to `OptimizeConfig` dataclass
- Copy `create_pruner()` method from `$TEMPLATE_DIR/config.py` into `OptimizeConfig` (after `_create_sampler()`); it uses `importlib` to instantiate the pruner class from `pruner["name"]` and `pruner.get("kwargs", {})`

### configs/optimize_template.yaml

**Action:** Add section from `$TEMPLATE_DIR/configs/optimize_template.yaml`

Fields to add under `pruner:`:
- `name:` — fully qualified class path (e.g., `pruner.PFLPruner`)
- `kwargs:` — sub-fields `n_startup_trials`, `n_warmup_epochs`, `top_k`, `target_epoch`

### cli.py / main.py

**Action:** Modify existing file

Changes needed:
- In the `train` command's HPO branch: call `opt_config.create_pruner()` to create the pruner object
- Pass `pruner=pruner` to every `run(...)` call inside the objective function

---

## M2: NaN Detection + Checkpoint (v2 → v3)

**Detect:** `grep -c "class NaNDetectionCallback" callbacks.py` returns 0

### callbacks.py

**Action:** Modify existing file

Changes needed:
- Add `import math` at the top if not already present
- Add `NaNDetectionCallback` (priority=5) before `EarlyStoppingCallback`; copy from `$TEMPLATE_DIR/callbacks.py`; constructor sets `self.nan_detected = False`; hook `on_epoch_end` checks `math.isnan(train_loss) or math.isnan(val_loss)` and sets flag
- Add `CheckpointCallback` (priority=95) after `EarlyStoppingCallback`; copy from `$TEMPLATE_DIR/callbacks.py`; constructor `__init__(self, checkpoint_manager, config_hash: str = "")`; hook `on_epoch_end` calls `checkpoint_manager.maybe_save(...)` passing early stopping state extracted from the callbacks list

### config.py

**Action:** Modify existing file

Changes needed:
- Add `EarlyStoppingConfig` dataclass (before `RunConfig`) — copy from `$TEMPLATE_DIR/config.py`; fields: `enabled: bool`, `patience: int`, `mode: str`, `min_delta: float`
- Add `CheckpointConfig` dataclass (after `EarlyStoppingConfig`) — copy from `$TEMPLATE_DIR/config.py`; fields: `enabled: bool`, `save_every_n_epochs: int`, `keep_last_k: int`, `save_best: bool`, `monitor: str`, `mode: str`
- Add `early_stopping_config: EarlyStoppingConfig` field to `RunConfig` (default factory)
- Add `checkpoint_config: CheckpointConfig` field to `RunConfig` (default factory)
- In `RunConfig.__post_init__`: add dict-to-dataclass coercion for both new fields (if value is a dict, construct the dataclass from it)

### checkpoint.py

**Action:** Create from `$TEMPLATE_DIR/checkpoint.py`

Key components:
- `CheckpointManager` — constructor params `run_dir`, `save_every_n`, `keep_last_k`, `save_best`, `monitor`, `mode`; class constant `CHECKPOINT_VERSION = 1`; methods: `save_checkpoint(path, model, optimizer, scheduler, epoch, val_loss, metrics, early_stopping_state, config_hash)`, `load_checkpoint(path, model, optimizer, scheduler, device, config_hash)`, `maybe_save(epoch, model, optimizer, scheduler, val_loss, metrics, early_stopping_state, config_hash)`, `find_latest_checkpoint()`, `_cleanup_old_checkpoints()`, `_capture_rng_states()`, `_restore_rng_states(rng)`
- `SeedManifest` — tracks completed seeds for multi-seed resume; constructor param `group_path`; methods: `mark_complete(seed, val_loss, wandb_run_id, metrics)`, `is_complete(seed)`, `get_total_loss()`, `get_complete_count()`; persists as `seed_manifest.json`

### util.py

**Action:** Modify existing file

Changes needed:
- Add imports: `CheckpointManager`, `SeedManifest` from `checkpoint`; `NaNDetectionCallback`, `CheckpointCallback` from `callbacks`
- In `Trainer.train()`: after each epoch's callbacks fire, check if any `NaNDetectionCallback` has `nan_detected = True`; if so, set `val_loss = math.inf` and break
- In `run()`: create `SeedManifest(group_path)` before the seed loop
- In the seed loop: skip seeds where `manifest.is_complete(seed)` returns True
- In the seed loop: if `run_config.checkpoint_config.enabled`, create `CheckpointManager` from config fields and append `CheckpointCallback(ckpt_manager, config_hash)` to callbacks list
- After each seed completes: call `manifest.mark_complete(seed, val_loss)` and break the seed loop if `math.isinf(val_loss)`
- Return `manifest.get_total_loss()` divided by completed seed count

### configs/run_template.yaml

**Action:** Add section from `$TEMPLATE_DIR/configs/run_template.yaml`

Fields to add:
- `early_stopping_config:` — sub-fields `enabled`, `patience`, `mode`, `min_delta`
- `checkpoint_config:` — sub-fields `enabled`, `save_every_n_epochs`, `keep_last_k`, `save_best`, `monitor`, `mode`

---

## M3: Modular CLI (v3 → v4)

**Detect:** `test -f cli.py` fails (cli.py does not exist)

### cli.py

**Action:** Copy from `$TEMPLATE_DIR/cli.py`

Key components:
- `app` — `typer.Typer` instance
- `console` — `rich.console.Console` instance
- `train(run_config, device, optimize_config)` command — handles both normal training and HPO branch
- `validate(run_config)` command — checks structural and runtime config correctness
- `preview(run_config)` command — prints model, optimizer, scheduler, criterion summary
- `analyze(project, group, seed, device)` command — interactive (using `beaupy`) or non-interactive model analysis
- Entry point: `if __name__ == "__main__": app()`

Dependencies to add if not present: `typer`, `rich`, `beaupy`

### main.py

**Action:** No changes required

`main.py` remains as a legacy argparse entry point. Existing scripts calling `python main.py --run_config ...` continue to work unchanged.

---

## M4: Data Decoupling (v4 → v5)

**Detect:** `grep -c "data: str" config.py` returns 0

### config.py

**Action:** Modify existing file

Changes needed:
- Add `data: str` field to `RunConfig` (after `criterion_config`); default value is `"util.load_data"`
- In `RunConfig.__post_init__`: validate that `self.data` contains at least one `"."` (module.function format); raise `ValueError` if not
- In `validate_for_execution()`: add `("data", self.data)` to the import path check list
- Add `load_data()` method to `RunConfig` (after `create_criterion()`); copy from `$TEMPLATE_DIR/config.py`; uses `importlib` to split on the last `"."`, import the module, and call the function
- Add `validate_semantics()` method to `RunConfig` (after `validate_for_execution()`); copy from `$TEMPLATE_DIR/config.py`; returns a list of issue strings covering: non-positive lr, duplicate seeds, scheduler-specific constraint checks (HyperbolicLR `upper_bound >= total_steps`, CosineAnnealingLR `T_max == epochs`), and early stopping patience vs epochs check

### cli.py / main.py

**Action:** Modify existing file

Changes needed:
- Remove `from util import load_data` imports
- Replace all direct `load_data()` calls with `base_config.load_data()` (or `config.load_data()` in the `analyze` command)

### YAML configs

**Action:** Add `data:` field to all existing run configs that have `criterion_config` but no `data:` field

- Default value: `util.load_data`
- For recipe-specific loaders (e.g., `recipes/regression/data.py`), use the fully qualified path: `recipes.regression.data.load_data`

---

## M5: Diagnostics + Preflight + HPO Report (v5 → v6)

**Detect:** `grep -c "class GradientMonitorCallback" callbacks.py` returns 0

### callbacks.py

**Action:** Modify existing file

Changes needed:
- Add `GradientMonitorCallback` (priority=12) — copy from `$TEMPLATE_DIR/callbacks.py`; constructor params `warn_threshold: float`; tracks `_step_grad_norms` and `epoch_max_grad_norms`; hooks: `on_train_epoch_begin` (reset state), `on_train_step_end` (accumulate gradient norm across all params, warn if above threshold), `on_epoch_end` (append epoch max, write to `trainer._max_grad_norm`)
- Add `OverfitDetectionCallback` (priority=75) — copy from `$TEMPLATE_DIR/callbacks.py`; constructor params `warmup_epochs: int`, `window_size: int`; hooks: `on_epoch_end` — after warmup, checks if recent train losses are decreasing while recent val losses are increasing; if so, computes gap ratio and writes to `trainer._overfit_gap_ratio`
- Update `WandbLoggingCallback.on_epoch_end`: after `log_dict.update(metrics)`, check for `trainer._max_grad_norm` and `trainer._overfit_gap_ratio` attributes (using `hasattr`) and add them to `log_dict` if present

### util.py

**Action:** Modify existing file

Changes needed:
- Add `GradientMonitorCallback`, `OverfitDetectionCallback` to imports from `callbacks`
- In `Trainer.__init__`: add `self._max_grad_norm: float | None = None`, `self._overfit_gap_ratio: float | None = None`, and `self._loss_prediction: float | None = None` (the last is written by `LossPredictionCallback` from M1 but should be initialized here for safety)
- In `run()` callbacks list: insert `GradientMonitorCallback()` after `NaNDetectionCallback()` (from M2) and `OverfitDetectionCallback()` after `LossPredictionCallback` (from M1). The full callback order should now be: `OptimizerModeCallback` (M1), `NaNDetectionCallback` (M2), `GradientMonitorCallback` (M5), `LossPredictionCallback` (M1), `OverfitDetectionCallback` (M5), then logging/checkpoint callbacks

### cli.py

**Action:** Modify existing file

Changes needed:
- Add `preflight` command — copy from `$TEMPLATE_DIR/cli.py`; signature: `preflight(run_config: str, device: str, json_output: bool)`; runs tier-1 (structural), tier-2 (runtime), and tier-3 (semantic) validation, then prints a rich table or JSON report
- Add `hpo-report` command — copy from `$TEMPLATE_DIR/cli.py`; command name `"hpo-report"`, function name `hpo_report`; signature params: `db`, `study_name`, `opt_config`, `top_k`, `json_output`; loads Optuna study and prints top trials table

For both commands, copy the full implementations from `$TEMPLATE_DIR/cli.py` — they are ~120 lines each with non-trivial rich table formatting.

---

## M6: Dual Logging + TUI Monitor + Provenance (v6 → v7)

**Detect:** `grep -c "class CSVLoggingCallback" callbacks.py` returns 0

### config.py

**Action:** Modify existing file

Changes needed:
- Add `logging: str` field to `RunConfig` with default `"wandb"`
- Add `monitor: str` field to `RunConfig` with default `"val_loss"` — forward-compatible field for checkpoint monitoring configuration at the run level
- In `RunConfig.__post_init__`: validate that `self.logging` is one of `"wandb"` or `"tui"`; raise `ValueError` otherwise

### callbacks.py

**Action:** Modify existing file

Changes needed:
- Add `import csv` at the top if not already present
- Add `CSVLoggingCallback` (priority=81) — copy from `$TEMPLATE_DIR/callbacks.py`; constructor param `csv_path: str`; maintains `_fieldnames` list and `_rows` list; hook `on_epoch_end` collects epoch, train_loss, val_loss, lr, metrics, `_max_grad_norm`, `_overfit_gap_ratio`, `_loss_prediction` from trainer; handles dynamic column expansion by rewriting the entire CSV when new keys appear (`_flush_all()` method), otherwise appends a single row
- Add `TUILoggingCallback` (priority=80) — copy from `$TEMPLATE_DIR/callbacks.py`; no constructor params; hook `on_train_begin` prints a header separator; hook `on_epoch_end` prints a formatted line with epoch counter, train/val loss, lr, any float metrics, grad norm, and predicted final loss; hook `on_train_end` prints a footer separator
- Add `LatestModelCallback` (priority=96) — copy from `$TEMPLATE_DIR/callbacks.py`; constructor param `save_path: str`; hook `on_epoch_end` calls `torch.save(trainer.model.state_dict(), self.save_path)`

### provenance.py

**Action:** Create from `$TEMPLATE_DIR/provenance.py`

Key components:
- `capture_environment() -> dict` — captures Python version, platform, hostname, torch version, CUDA availability and version, GPU names and memory, cuDNN version, numpy version, git commit hash and dirty flag, relevant environment variables (`PYTHONHASHSEED`, `OMP_NUM_THREADS`, `MKL_NUM_THREADS`, `CUDA_VISIBLE_DEVICES`, `CUBLAS_WORKSPACE_CONFIG`)
- `compute_config_hash(config) -> str` — SHA-256 of canonical JSON serialization of the config dataclass (sorted keys, excludes `_frozen`)
- `capture_run_metadata(model, device, start_time, end_time) -> dict` — captures training time, device, total/trainable parameter counts, peak GPU memory if applicable
- `save_provenance(run_path, config, model, device, start_time, end_time)` — calls the above three functions; writes `env_snapshot.yaml` and `run_metadata.yaml` (with `config_hash` included) to `run_path`

### cli.py

**Action:** Modify existing file

Changes needed:
- Add `doctor` command — copy from `$TEMPLATE_DIR/cli.py`; no params; calls `capture_environment()` from `provenance` and renders a rich table with rows for Python version, PyTorch version, CUDA status (with per-GPU name/memory rows), wandb login status, and required package versions (`torch`, `numpy`, `optuna`, `wandb`, `tqdm`, `rich`, `beaupy`, `scienceplots`)
- Add `monitor` command — copy from `$TEMPLATE_DIR/cli.py`; params: `path` (optional path to `metrics.csv` or its parent dir), `interval` (refresh interval in ms); resolves the Rust binary at `tools/monitor/target/release/training-monitor` relative to `__file__`; if binary is missing, builds it via `cargo build --release` in `tools/monitor/`; if `path` is None, auto-detects the most recently modified `metrics.csv` under `runs/`; launches the binary as a subprocess

### util.py

**Action:** Modify existing file

Changes needed:
- Add `CSVLoggingCallback`, `TUILoggingCallback`, `LatestModelCallback` to imports from `callbacks`
- Add `from provenance import save_provenance, compute_config_hash` import
- In `run()`: read `use_wandb = run_config.logging == "wandb"` before building the callbacks list
- In `run()` callbacks list: conditionally append `WandbLoggingCallback()` if `use_wandb`, else `TUILoggingCallback()`
- In `run()` callbacks list: always append `CSVLoggingCallback(f"{run_path}/metrics.csv")` and `LatestModelCallback(f"{run_path}/latest_model.pt")`
- In `run()`: record `start_time = time.time()` before `trainer.train(...)` and `end_time = time.time()` after
- In `run()`: call `save_provenance(run_path, run_config, model, device, start_time, end_time)` after saving `model.pt`

### Trainer self-logging cleanup (CRITICAL)

**Action:** Remove legacy CSV/logging code from `Trainer` (or user's custom trainer)

If the project's `Trainer` class (in `util.py` or a separate module) has **its own CSV logging** (e.g., `_csv_log_path`, inline `csv.writer` calls, or `tqdm.write` of metrics in `train()`), you **MUST** remove that code. Otherwise:
- The Trainer's self-logging and `CSVLoggingCallback` will fight over the same CSV file, or write to different files
- `TUILoggingCallback` output will be duplicated with the Trainer's own `tqdm.write` calls
- The TUI monitor will read incomplete/malformed CSVs (e.g., only 4 columns instead of 7+)

**How to identify:** Search the user's `Trainer` class for:
- `csv.writer` / `csv.DictWriter` / `_csv_log_path` / `csv_path` — inline CSV writing
- `tqdm.write(f"epoch` or similar formatted metric output — inline terminal logging
- `wandb.log` called directly inside Trainer methods — inline wandb logging

**How to fix:** Remove all inline logging from Trainer methods. All metric logging now flows through the callback system:
- `CSVLoggingCallback` handles CSV writing (collects from trainer attributes + metrics dict)
- `TUILoggingCallback` handles terminal output
- `WandbLoggingCallback` handles wandb logging
- `GradientMonitorCallback` sets `trainer._max_grad_norm` (read by logging callbacks)
- `LossPredictionCallback` sets `trainer._loss_prediction` (read by logging callbacks)

The Trainer's only responsibility is to call `callbacks.fire("on_epoch_end", ...)` with `train_loss`, `val_loss`, and `metrics` dict. The callbacks handle everything else.

### configs/run_template.yaml

**Action:** Add field from `$TEMPLATE_DIR/configs/run_template.yaml`

Fields to add:
- `logging:` — value is either `wandb` or `tui`; add after the `device:` field

### tools/monitor/ (Rust TUI)

**Action:** Copy directory from `$TEMPLATE_DIR/tools/monitor/`

The directory contains a Rust workspace with a binary crate `training-monitor`. It reads `metrics.csv` in real time and renders a live terminal dashboard with loss curves, learning rate, and gradient norm plots. The `monitor` CLI command builds it automatically on first use via `cargo build --release`. Requires a Rust toolchain (`rustc` / `cargo`).

### Legacy filename migration

If your project has scripts or code referencing `train_log.csv`, rename **all** occurrences to `metrics.csv`. The CSV logging callback writes to `metrics.csv` (not configurable). Affected locations:
- `util.py` — any hardcoded `train_log.csv` paths must become `metrics.csv`
- User scripts for plotting or analysis
- The Rust TUI monitor (`tools/monitor/`) expects `metrics.csv`

### CSV column consistency (important)

The CSV column names must be consistent across **three** locations:
1. `CSVLoggingCallback._collect_metrics()` in `callbacks.py` — defines which columns are written
2. `_list_runs()` in `cli.py` — defines the `known` set for detecting extra columns: `{"epoch", "train_loss", "val_loss", "lr", "max_grad_norm", "predicted_final_loss"}`
3. `KNOWN` const in `tools/monitor/src/main.rs` — the Rust TUI's known column set

If you add custom metrics to the CSV, you must update all three locations or the TUI monitor and `--list` command will misclassify them.

---

## M7: TUI Monitor Tabs + CLI Enhancements (v7 → v8)

**Detect:** `grep -c "def update_skills" cli.py` returns 0

### tools/monitor/src/main.rs

**Action:** Replace from `$TEMPLATE_DIR/tools/monitor/src/main.rs`

Changes from previous version:
- `MetricRow` struct gains `extras: Vec<Option<f64>>` field for dynamic CSV columns
- `App` struct gains `active_tab: usize` and `extra_columns: Vec<String>` for tab navigation
- `try_reload()` now detects all CSV columns beyond the known set (`epoch`, `train_loss`, `val_loss`, `lr`, `max_grad_norm`, `predicted_final_loss`) and parses them into `extras`
- New rendering: `render_tab_bar()` shows tab names with `ratatui::widgets::Tabs`, `render_overview()` replaces the old monolithic render, `render_extra_tab()` draws a full-height chart for one extra column
- `render_generic_chart()` handles data with negative values (symlog transform)
- `handle_event()` adds `KeyCode::Right`/`KeyCode::Left`/`KeyCode::Tab`/`KeyCode::BackTab` for tab switching
- Status bar help text conditionally shows `←→: tabs` when extra columns are present
- After replacing the file, rebuild: `cd tools/monitor && cargo build --release`

### cli.py

**Action:** Modify existing file

Changes needed:

1. **Add `_list_runs()` helper** — copy from `$TEMPLATE_DIR/cli.py`, search for `def _list_runs`. Place it immediately before the existing `def monitor` function. This function scans `runs/**/metrics.csv`, parses path components (project/group/seed), reads epoch count and extra CSV columns, returns list sorted by modification time.

2. **Update existing `monitor` command** — find the existing `def monitor(` function and:
   - Add parameter: `list_runs: bool = typer.Option(False, "--list", help="List available runs")`
   - Add the `--list` branch at the top of the function body (before the monitor binary resolution). Copy the `if list_runs:` block from `$TEMPLATE_DIR/cli.py` — it calls `_list_runs()`, renders a Rich table (extra metrics column is truncated to 5 entries with a "+N more" suffix), then uses `beaupy.select()` for interactive run selection and launches the monitor for the chosen run

3. **Add `update_skills` command** — copy from `$TEMPLATE_DIR/cli.py`, search for `def update_skills`. Place it before `if __name__ == "__main__":`. This command uses `import shutil` and `from pathlib import Path` (imported inside the function), resolves template skills at `skills/` relative to `__file__`, supports `--agent {claude,codex,forge}`, installs as symlink by default (or copy with `--copy`) to the selected agent skill directory, and supports `--uninstall`

---

## M8: HPO TUI Monitor (v8 → current)

**Detect:** `test -f tools/monitor/src/hpo/mod.rs` fails

### tools/monitor/

**Action:** Replace from `$TEMPLATE_DIR/tools/monitor/`

Changes from previous version:
- `Cargo.toml` gains `rusqlite = { version = "0.35", features = ["bundled"] }` and `glob = "0.3"` dependencies
- `src/main.rs` slimmed to CLI parsing + mode dispatch; adds `--hpo <DB_PATH>` and `--study <NAME>` flags; `path` argument becomes optional (not needed in HPO mode)
- `src/charts.rs` — new module: shared `MetricRow`, `LogState`, symlog, label formatting, chart rendering functions extracted from old `main.rs`
- `src/training.rs` — new module: training mode `App` struct and rendering, extracted from old `main.rs`
- `src/hpo/mod.rs` — new module: `HpoApp`, `HpoData`, `TrialInfo` structs, SQLite DB polling via `rusqlite`, event handling, `run_hpo()` entry point
- `src/hpo/views.rs` — new module: 4-tab HPO rendering (Overview convergence curve, Parameters scatter grid, Best Trial training curves, Trials table with detail view)
- After replacing, rebuild: `cd tools/monitor && cargo build --release`
- Note: first build with `rusqlite` bundled feature will compile SQLite from source (~40s)

### cli.py

**Action:** Modify existing file

Changes needed:
- Add `hpo: bool = typer.Option(False, "--hpo", help="HPO monitor mode")` parameter to existing `monitor` command
- Add `y_min` and `y_max` optional float parameters for Y-axis bounds
- Add HPO branch before the existing `if list_runs:` block: auto-detect `.db` files (beaupy selection if multiple), resolve and build monitor binary (same as training mode), launch `training-monitor --hpo <db_path> --interval <interval>`, pass `--y-min`/`--y-max` if specified

---

## M9: wandb Toggle (v9 → current)

**Detect:** `grep -c "logging: str" config.py` returns non-zero (old `logging` field still present)

### config.py

**Action:** Modify existing file

Changes needed:
- Replace `logging: str = "wandb"` field in `RunConfig` with `wandb: bool = True`
- Replace the validation block that checks `self.logging not in ("wandb", "tui")` with a type check: `if not isinstance(self.wandb, bool): raise ValueError(...)`

### util.py

**Action:** Modify existing file

Changes needed:
- In `run()`: change `use_wandb = run_config.logging == "wandb"` to `use_wandb = run_config.wandb`
- In `run()` callbacks list: always append `TUILoggingCallback()`, then conditionally append `WandbLoggingCallback()` if `use_wandb` (previously was either/or)

### callbacks.py

**Action:** Modify existing file

Changes needed:
- In `WandbLoggingCallback.on_epoch_end()`: remove the terminal print block (`if epoch % 10 == 0 ...` with `tqdm.write`) since `TUILoggingCallback` now always handles terminal output
- In `CSVLoggingCallback._collect_metrics()`: change optional fields (`max_grad_norm`, `overfit_gap_ratio`, `predicted_final_loss`) from always-present-with-empty-string to only-included-when-not-None. Previously these fields were always set (e.g., `row["max_grad_norm"] = grad if grad is not None else ""`), now they are conditionally included (e.g., `if grad is not None: row["max_grad_norm"] = grad`). This makes columns appear dynamically at the exact epoch the data first becomes available, triggering `_flush_all()` to rewrite the CSV with the new column header and empty values for prior epochs. This also applies to any arbitrary metrics passed via the `metrics` dict — the dynamic column mechanism (`new_keys` detection → `_flush_all()`) handles them automatically

### configs/run_template.yaml

**Action:** Modify existing file

Changes needed:
- Replace `logging: wandb` field with `wandb: true`

### User config migration

For each existing YAML config file:
- If `logging: wandb` is present, replace with `wandb: true`
- If `logging: tui` is present, replace with `wandb: false`
- If `logging:` field is absent, no action needed (default is `wandb: true`)

---

## M10: Resume from latest_model.pt (v10 → v11)

**Detect:**
- `grep -c "def find_resume_checkpoint" "$TEMPLATE_DIR/checkpoint.py"` returns non-zero in the latest template, but zero in the user's project, OR
- `grep -c "start_epoch" "$TEMPLATE_DIR/util.py"` returns non-zero in the latest template, but zero in the user's project

This migration promotes the always-on `latest_model.pt` from a weights-only
file to a full training-state checkpoint and wires a `--resume` flag through
the CLI so an interrupted run can be continued from `latest_model.pt`.

### checkpoint.py

**Action:** Modify existing file

Copy the following from `$TEMPLATE_DIR/checkpoint.py`:
- Module-level `CHECKPOINT_VERSION` constant (replaces the class attribute on `CheckpointManager`)
- Module-level helpers: `capture_rng_states`, `restore_rng_states`, `build_checkpoint_dict`, `save_checkpoint`, `load_checkpoint`, `find_resume_checkpoint`
- The new instance methods on `CheckpointManager` (`save_checkpoint`, `load_checkpoint`) become thin wrappers around the module-level helpers; `maybe_save` no longer writes `latest.pt` (that filename is retired in favor of `latest_model.pt`, which is now always-on via `LatestModelCallback`)
- `CheckpointManager.__init__` keeps `best_value` as before; `save_checkpoint` now passes `self.best_value` so resume can restore it

Search the latest template for: `def find_resume_checkpoint`, `def save_checkpoint`, `def load_checkpoint`, `def build_checkpoint_dict` and copy verbatim.

### callbacks.py

**Action:** Modify existing file

Replace the existing `LatestModelCallback` class. In the latest template:
- `LatestModelCallback.__init__` takes `(save_path, config_hash="", checkpoint_manager=None)`
- `on_epoch_end` collects the early-stopping callback's `state_dict()` from the trainer, reads `checkpoint_manager.best_value` (if provided), and calls the module-level `checkpoint.save_checkpoint(...)` to persist a full training-state dict (model + optimizer + scheduler + RNG + early-stopping state + best_value + config_hash)

Search the latest template for: `class LatestModelCallback` and copy the new body verbatim.

### util.py

**Action:** Modify existing file

Two changes:

1. `Trainer.train` gains a `start_epoch: int = 0` parameter. The epoch loop becomes `for epoch in tqdm(range(start_epoch, epochs), ...)` and an early no-op branch returns when `start_epoch >= epochs`. Search for `def train` inside `class Trainer` and copy the new body.

2. `run()` gains a `resume: bool = False` parameter. Inside the seed loop:
   - Compute `run_path` and `config_hash = compute_config_hash(run_config)` BEFORE building callbacks
   - When `resume=True`, call `find_resume_checkpoint(run_path)`; if a `latest_model.pt` exists, call `load_checkpoint(...)` (config-hash check enforced) to restore model/optimizer/scheduler/RNG and compute `start_epoch = checkpoint["epoch"] + 1`
   - When constructing `EarlyStoppingCallback`, call `cb.load_state_dict(resumed_ckpt["early_stopping_state"])` if a checkpoint was loaded
   - When constructing `CheckpointManager`, set `ckpt_manager.best_value = resumed_ckpt["best_value"]` if available
   - Pass `checkpoint_manager=ckpt_manager` and `config_hash=config_hash` to `LatestModelCallback(...)`
   - Forward `start_epoch=start_epoch` to `trainer.train(...)`

Search the latest template for: `def run(` in `util.py` and copy the new orchestration verbatim. Also update the import line: `from checkpoint import CheckpointManager, SeedManifest, find_resume_checkpoint, load_checkpoint`.

### cli.py

**Action:** Modify existing file

Add a `resume: bool = typer.Option(False, "--resume", help=...)` parameter to the `train` command and forward it to `run(...)` in the non-HPO branch. In the HPO branch, print a warning that `--resume` is ignored (per-trial group names depend on trial numbers).

Search the latest template for: `def train(` in `cli.py` and copy the parameter signature + branching verbatim.

### main.py

**Action:** Modify existing file

Add `parser.add_argument("--resume", action="store_true", ...)` and forward `resume=args.resume` to `run(...)` in the non-HPO branch. Print the same HPO warning in the HPO branch.

### Tests

**Action:** Modify existing files

- `tests/test_checkpoint.py`: import `find_resume_checkpoint`, `load_checkpoint`, `save_checkpoint` from `checkpoint`; add `test_module_save_load_round_trip` (covers full state restoration via the module-level API) and `test_find_resume_checkpoint`
- `tests/test_trainer.py`: add `test_trainer_resumes_from_start_epoch` and `test_trainer_no_op_when_start_epoch_at_or_past_end`
- `tests/test_callbacks.py`: import `LatestModelCallback` and `default_run_config`; add `test_latest_model_callback_writes_full_checkpoint` (verifies the full-state keys land on disk)

Copy the test functions verbatim from the latest template's `tests/`.

### Behavior summary

After migration:
- `latest_model.pt` always contains full training state (model + optimizer + scheduler + RNG + early-stopping + best_value + config_hash); resume works without enabling `checkpoint_config`
- `checkpoint_config.enabled` continues to gate `best.pt` and periodic `checkpoint_epoch_*.pt` snapshots; the redundant `latest.pt` (formerly written by `CheckpointManager`) is gone
- `python -m cli train <config> --resume` (or `python main.py --run_config <config> --resume`) resumes each non-completed seed from its `latest_model.pt`; a config-hash mismatch raises `ValueError` to prevent silently resuming with a changed config
- HPO mode ignores `--resume` (per-trial group names embed `[trial.number]`, so per-trial resume isn't meaningful — the seed-level skip via `SeedManifest` already handles trial-level resumption when re-running a study)

---

## M11: Training Correctness Fixes (v11 → v12)

**Detect:** Any of these returns zero in the user's project but non-zero in `$TEMPLATE_DIR`:
- `grep -c "def discard_trial" pruner.py`
- `grep -c "def atomic_torch_save" checkpoint.py`
- `grep -c "SUPPORTED_MONITORS\|def monitor_mode" config.py` (M15 removes `SUPPORTED_MONITORS`; `monitor_mode` replaces it as the marker)
- `grep -c "resume_from_epoch" callbacks.py`

This migration contains bug fixes only. No new features or config fields are added. Several fixes change observable behavior; see the summary at the end.

### checkpoint.py

**Action:** Modify existing file

Copy from `$TEMPLATE_DIR/checkpoint.py`:
- Module-level helpers `_atomic_write(path, write_fn)` and `atomic_torch_save(obj, path)` (temp file in the same directory, then `os.replace`). Add `import re` and `import tempfile`.
- `save_checkpoint` now calls `atomic_torch_save` instead of `torch.save`.
- `SeedManifest.save` now writes through `_atomic_write`.
- `CheckpointManager._epoch_of(path)` staticmethod; `_cleanup_old_checkpoints` sorts with `key=self._epoch_of` (numeric) instead of a plain `sorted()`.
- `restore_rng_states`: pass `rng["torch_cpu"].cpu()` to `torch.random.set_rng_state`, and restore CUDA states per index with `torch.cuda.set_rng_state(state.cpu(), idx)` for `idx < torch.cuda.device_count()`. `load_checkpoint` maps every tensor to the training device, so without `.cpu()` `--resume` on CUDA fails with `TypeError: RNG state must be a torch.ByteTensor`.

### callbacks.py

**Action:** Modify existing file

Copy from `$TEMPLATE_DIR/callbacks.py`:
- Module-level helper `_losses_finite(train_loss, val_loss)`.
- `NaNDetectionCallback.on_epoch_end` now uses `_losses_finite`, so it detects Inf as well as NaN.
- `CheckpointCallback.on_epoch_end` and `LatestModelCallback.on_epoch_end` return early when losses are non-finite.
- `EarlyStoppingCallback.on_val_end`: improvement is `value < best - min_delta*|best|` (min) / `value > best + min_delta*|best|` (max), a strict comparison.
- `CSVLoggingCallback.__init__(csv_path, resume_from_epoch=None)` plus the new `_load_existing(resume_from_epoch)` method.

### pruner.py

**Action:** Modify existing file

- Add `BasePruner.discard_trial(trial_id)` (removes the trial without recording it).
- `PFLPruner._check_and_insert` skips non-finite `(loss, pfl)` pairs.
- If the user has a custom `BasePruner` subclass that overrides `complete_trial`, it keeps working. Pruned/failed trials simply stop reaching `complete_trial`.

### util.py

**Action:** Modify existing file. Do NOT overwrite the user's `load_data()`.

- `Trainer.train_epoch`: compute `loss_val = loss.item()` once; if `not math.isfinite(loss_val)`, log and `return loss_val` **before** `zero_grad/backward/step`. Pass `loss=loss_val` to `on_train_step_end`.
- `run()`:
  - add `trial_finished = False` and `trial_diverged = False` before the `try:`; set `trial_diverged = True` before the `break` on an `inf` seed loss, and `trial_finished = not trial_diverged` after the seed loop;
  - in `finally:` call `pruner.complete_trial(...)` only when `trial_finished`, otherwise `pruner.discard_trial(...)` (each guarded by `hasattr`); a diverged trial is discarded because its curve only holds the finite epochs before divergence;
  - the generic `except Exception` branch now re-raises the original exception (after `wandb.finish(exit_code=1)`) instead of `raise optuna.TrialPruned()`;
  - pass `resume_from_epoch=start_epoch if resumed_ckpt is not None else None` to `CSVLoggingCallback`;
  - right after `load_checkpoint(...)` on resume, call `scheduler.step()` once (inside `warnings.catch_warnings()` ignoring the "Detected call of `lr_scheduler.step()`" warning; add `import warnings`): checkpoints are saved before the epoch's scheduler step, so without it the resumed run is one LR step behind;
  - the `model.pt` save block: if `val_loss` is non-finite and `latest_model.pt` exists, load its `model_state_dict` first; save with `atomic_torch_save`;
  - add `atomic_torch_save` to the `from checkpoint import (...)` line.

### config.py

**Action:** Modify existing file

- Module-level `SUPPORTED_MONITORS = ("val_loss",)`.
- `RunConfig.__post_init__`: reject `monitor` / `checkpoint_config.monitor` values not in `SUPPORTED_MONITORS`, and `checkpoint_config.mode` not in `("min", "max")`.
- New `OptimizeConfig.__post_init__`: validate `metric` (in `SUPPORTED_MONITORS`) and `direction` (`minimize`/`maximize`).
- `OptimizeConfig._create_sampler`: copy the kwargs dict (no mutation of `self.sampler`), and `setdefault("seed", self.seed)` when the sampler signature accepts `seed` (`inspect.signature`). Add `import inspect`.

### cli.py / main.py

**Action:** Modify existing files

- Add `catch=(RuntimeError,)` to `study.optimize(...)` in the HPO branch.

### Tests

Copy from `$TEMPLATE_DIR/tests/`: the new `tests/test_pruner.py`, plus the new test functions in `test_callbacks.py` (CSV resume, early-stopping sign/plateau, Inf detection, non-finite latest skip), `test_checkpoint.py` (numeric cleanup order, atomic save), `test_config.py` (monitor/metric validation, sampler seed), and `test_trainer.py` (error propagation, divergence keeps last finite weights).

### Behavior summary (what users will notice)

- Periodic checkpoint cleanup keeps the newest `keep_last_k` epochs even past epoch 9/99.
- `--resume` keeps the existing `metrics.csv` history (rows for re-run epochs are dropped).
- PFL pruning thresholds are no longer loosened by pruned trials; `n_startup_trials` now counts only completed trials.
- Early stopping is correct for negative losses, and a flat plateau with `min_delta=0` now stops (previously it never did).
- Training errors surface with their real type/traceback; in HPO they show up as `FAIL` trials (RuntimeError) or stop the study (other errors) instead of being reported as `PRUNED`.
- Inf losses stop training like NaN; a diverging batch no longer updates the weights; `latest_model.pt`, `best.pt` and `model.pt` never contain non-finite-epoch weights.
- HPO with the same `seed` is reproducible. Configs with `metric`/`monitor` other than `val_loss` now fail at load time instead of being silently ignored.
- Checkpoint / `model.pt` / `seed_manifest.json` writes are atomic.

---

## M12: HPO Pruner Persistence + Optuna Reporting + Objective (v12 → v13)

**Detect:** Any of these returns zero in the user's project but non-zero in `$TEMPLATE_DIR`:
- `grep -c "def sync_with_study" pruner.py`
- `grep -c "step_offset" callbacks.py`
- `grep -c "OBJECTIVES" util.py`

### pruner.py

**Action:** Modify existing file

Copy from `$TEMPLATE_DIR/pruner.py`:
- `BasePruner`: class attribute `STORAGE_ATTR = "pruner_seed_curves"`, methods `export_trial(trial_id)` and `sync_with_study(study)` (no-op in the base class).
- `PFLPruner.__init__`: `target_epoch: Optional[int] = None`, plus a `_auto_target_epoch` attribute; new `set_max_epochs(epochs)` method and `effective_target_epoch` property. `_predict_final_loss` uses `effective_target_epoch`.
- `PFLPruner.sync_with_study(study)`: rebuilds `top_pairs` / `completed_trials` from COMPLETE trials' `STORAGE_ATTR` user attribute.
- `PFLPruner._compute_trial_metrics`: averages only over seeds that have reported values.

### callbacks.py

**Action:** Modify existing file

Replace `PrunerCallback` with the template version: `__init__(pruner, trial, seed, step_offset=0)`. `on_val_end` always calls `trial.report(val_loss, step=step_offset + epoch)`, then uses `trial.should_prune()` for `optuna.pruners.BasePruner` instances and `pruner.report/should_prune` otherwise.

### util.py

**Action:** Modify existing file. Do NOT overwrite the user's `load_data()`.

- `predict_final_loss`: evaluate the fitted curve at `t = max_epochs - 1` (0-based final epoch).
- New module-level `OBJECTIVES` and `best_val_loss_from_csv(csv_path)`.
- `run(..., objective="final")`:
  - validates `objective`;
  - at registration, calls `pruner.set_max_epochs(run_config.epochs)` **before** `pruner.sync_with_study(trial.study)`, then `register_trial`;
  - iterates `for seed_idx, seed in enumerate(seeds)` and adds `PrunerCallback(pruner, trial, seed, step_offset=seed_idx * run_config.epochs)` whenever `trial is not None` (even without a pruner);
  - `manifest.mark_complete(seed, val_loss, metrics={"best_val_loss": ...})`;
  - in `finally`, when the trial finished, stores `pruner.export_trial(...)` with `trial.set_user_attr(pruner.STORAGE_ATTR, ...)` before `complete_trial`;
  - returns `manifest.get_mean("best_val_loss" if objective == "best" else "val_loss")`.

### checkpoint.py

**Action:** Modify existing file

- Add `SeedManifest.get_mean(key="val_loss")`. It falls back to `val_loss` for seeds recorded without that metric.

### config.py

**Action:** Modify existing file

- `OptimizeConfig`: new field `objective: str = "final"`. `__post_init__` validates `objective` and rejects `PFLPruner` with `direction != "minimize"`.
- `OptimizeConfig.create_study(project, pruner=None)`: attaches native `optuna.pruners.BasePruner` instances, otherwise `optuna.pruners.NopPruner()`. The sampler is created with `_create_sampler(seed_offset=self._existing_trial_count(storage))`, so a resumed study does not replay the proposals of its first run. (Without this, M11's seed forwarding makes a restarted TPE study re-propose identical parameters.)
- `RunConfig.validate_semantics`: warns when `scheduler_config.total_steps != epochs` for `ExpHyperbolicLRScheduler` / `HyperbolicLRScheduler`.

### cli.py / main.py

**Action:** Modify existing files

- `create_study(project=..., pruner=pruner)`
- `run(..., objective=<optimize config>.objective)` in the HPO objective.

### configs

- `configs/optimize_template.yaml`: add `objective: final` and comment out `target_epoch`.
- **User optimize configs:** an explicit `target_epoch` is still honored. Recommend removing it so it follows `epochs`.

### Tests

Copy the new test functions from `$TEMPLATE_DIR/tests/test_pruner.py` (sync/persistence, intermediate values, native pruner, target epoch, averaging, objective) and `tests/test_config.py` (`total_steps` warning, objective validation).

### Behavior summary

- A restarted study, or a second worker on the same storage, keeps PFL pruning state instead of re-running the startup phase.
- Optuna storage now contains intermediate values for every seed and epoch, at step `seed_idx * epochs + epoch`.
- `optuna.pruners.*` can be used as the pruner. Previously this crashed with `AttributeError`.
- With `target_epoch` unset, PFL predicts at the run's actual final epoch (previously a fixed 50).
- `objective: best` is available. The default `final` keeps the old objective value.
- `preflight` warns when `total_steps` != `epochs`.
- A restarted seeded study proposes new parameters instead of repeating its first trials.

---

## M13: Training Options + Fast Data Path (v13 → v14)

**Detect:** Any of these returns zero in the user's project but non-zero in `$TEMPLATE_DIR`:
- `grep -c "class TrainingConfig" config.py`
- `grep -c "class FastTensorLoader" util.py`
- `grep -c "step_grad_norms" util.py`

All new options default to the previous behavior. With default settings, results are bit-identical to v13 (same `metrics.csv` losses and `model.pt`).

### config.py

**Action:** Modify existing file

Copy from `$TEMPLATE_DIR/config.py`:
- New dataclass `TrainingConfig`. Fields: `grad_clip_norm`, `grad_accum_steps`, `amp`, `exclude_bias_norm_from_weight_decay`, `compile`, `num_workers`, `pin_memory`, `deterministic`, `fast_tensor_loader`; class attribute `HASH_EXEMPT`.
- `RunConfig.training_config: TrainingConfig` field (dict → dataclass conversion in `__post_init__`, plus validation of clip/accum/amp/num_workers).
- `RunConfig.create_optimizer`: with `exclude_bias_norm_from_weight_decay`, always split into a decay group (optimizer's configured or default `weight_decay`) and a `weight_decay: 0.0` group for `ndim < 2` params; do not gate on `optimizer_config["weight_decay"]` (AdamW decays by default).
- `RunConfig.gen_group_name`: appends `_gc_/_ga_/_amp_/_nwd_` suffixes only for non-default values.

### provenance.py

**Action:** Modify existing file

- Add `_normalize_training_config(config_dict)` and call it in `compute_config_hash`. It drops `HASH_EXEMPT` fields, and drops the whole section when the rest are defaults. **Required:** without it, every existing run's hash changes and `--resume` refuses old checkpoints.

### util.py

**Action:** Modify existing file. Do NOT overwrite the user's `load_data()`.

Copy from `$TEMPLATE_DIR/util.py`:
- `_AMP_DTYPES`, `make_grad_scaler(amp, device)`.
- `Trainer`:
  - new constructor kwargs `grad_clip_norm`, `grad_accum_steps`, `amp`, `scaler`;
  - new methods `_autocast`, `_grads`, `_optimizer_step`;
  - the rewritten `train_epoch` (accumulation with true group size, scaler, `step_grad_norms`) and `val_epoch` (device-side float64 accumulation, one sync).
  - **If the user customized `train_epoch`**, port only these pieces: the `_optimizer_step()` call (which replaces `zero_grad/backward/step`), the `_autocast()` context, and `self.step_grad_norms = []` at the start of the epoch.
- `_resolve_tensor_dataset`, `FastTensorLoader`, `_seed_worker`, `build_dataloaders(run_config, ds_train, ds_val)`.
- `run()`:
  - read `tc = run_config.training_config`;
  - `torch.use_deterministic_algorithms` when `tc.deterministic`;
  - create `scaler = make_grad_scaler(tc.amp, device)` **before** `load_checkpoint(..., scaler=scaler)`;
  - `model.compile()` when `tc.compile`;
  - pass `grad_clip_norm/grad_accum_steps/amp/scaler` to `Trainer`.
- Add `import contextlib`.

### callbacks.py

**Action:** Modify existing file

- Replace `GradientMonitorCallback` (it consumes `trainer.step_grad_norms` and syncs once per epoch; when that list is missing or empty, e.g. a subclass with its own `train_epoch`, it computes a device-side norm in `on_train_step_end`).
- Add the `_trainer_scaler(trainer)` helper; `CheckpointCallback` and `LatestModelCallback` pass `scaler=_trainer_scaler(trainer)`.

### checkpoint.py

**Action:** Modify existing file

- `build_checkpoint_dict`, `save_checkpoint`, `load_checkpoint`, `CheckpointManager.save_checkpoint/load_checkpoint/maybe_save` take `scaler=None`. When given, `scaler_state_dict` is saved and restored.

### cli.py / main.py

**Action:** Modify existing files

- Replace the two `DataLoader(...)` lines in the `train` path with `dl_train, dl_val = build_dataloaders(base_config, ds_train, ds_val)` (import from `util`).

### configs

- `configs/run_template.yaml` gains a documented `training_config:` section. **User configs:** no change required (the section is optional).

### Tests

Copy `$TEMPLATE_DIR/tests/test_training_options.py`.

### Behavior summary

- Host syncs per epoch drop from about (#params+1)×steps to about steps+2. In the template config, measured `.item()` calls went from 363 to 34 per epoch.
- For tensor datasets, `FastTensorLoader` removes per-sample Python indexing (template run, CPU: about 24% faster end to end) with identical batches.
- New opt-in options: gradient clipping, gradient accumulation, bf16/fp16 AMP (scaler state is checkpointed), no-decay groups for bias/norm, `torch.compile`, DataLoader workers/pinning, deterministic algorithms.
- Existing runs keep their config hash and group name.

---

## M14: Evaluation Methodology (v14 → v15)

**Detect:** Any of these returns zero in the user's project but non-zero in `$TEMPLATE_DIR`:
- `grep -c "def load_splits" config.py`
- `grep -c "def finalize_study" util.py`
- `grep -c "class BestWeightsCallback" callbacks.py`
- `grep -c "def hpo_finalize" cli.py`
- `grep -c "_exp_fit" util.py`
- `grep -c "def rank_reliability" pruner.py`
- `grep -c "rank_rho_min" configs/optimize_template.yaml`

This migration fixes the final-loss prediction, replaces the PFL pruning rule with a same-epoch, same-seed comparison gated by a rank check, adds a held-out test split, fresh-seed HPO finalization, per-epoch validation metrics, and an option to save the best-epoch weights. Existing runs keep their config hash. Several defaults change observable behavior; see the summary at the end.

### util.py

**Action:** Modify existing file. Do NOT overwrite the user's `load_data()`.

Copy from `$TEMPLATE_DIR/util.py`:
- Replace `predict_final_loss(losses, max_epochs)` and add the module-level `_PFL_MIN_POINTS` and `_exp_fit(b, s, y)`. The old version (EMA smoothing, three anchors at `n//3, 2n//3, n-1`, damped linear fallback) must be removed entirely: its anchors are unequally spaced while its formula assumes equal spacing. The new fit is used for the `predicted_final_loss` column and `PFLPruner.top_pairs` only, not for pruning decisions.
- `Trainer.__init__(..., metrics=None)`: store `self.metrics` (a `metrics.MetricRegistry` or `None`) and `self.last_val_metrics = {}`.
- `Trainer.val_epoch`: when `self.metrics` has entries, collect `y_pred.detach().float()` and `y` per batch, compute `self.metrics.compute(torch.cat(preds), torch.cat(targets))` once, prefix keys with `val_`, and pass the dict as `metrics=` to `on_val_end` (was `{}`).
- `Trainer.train`: pass `metrics=dict(self.last_val_metrics)` to `on_epoch_end` (was `{}`).
- **If the user customized `val_epoch`**, port only the prediction collection, the single `compute` call, and the two `metrics=` arguments.
- New functions `evaluate_model(model, dataset, criterion, device, batch_size, metric_names)`, `_T95`, `_t95(df)`, `summarize(values)`, `SPLITS`, `evaluate_group(project, group_name, split, device, seeds, splits)`, `fresh_seeds(n, exclude, salt)`, `finalize_study(base_config, opt_config, study, top_k, seeds, n_seeds, device, out_path)`. Place `evaluate_group` / `fresh_seeds` / `finalize_study` after `run()` (they call it).
- `run()`:
  - after the `CheckpointCallback` block: `use_best = tc.restore_best_weights or objective == "best"`, `best_path = f"{run_path}/best_weights.pt"`, and append `BestWeightsCallback(best_path, resume=resumed_ckpt is not None)` when `use_best`;
  - pass `metrics=MetricRegistry(run_config.metrics) if run_config.metrics else None` to `Trainer`;
  - in the `model.pt` save block, load `best_weights.pt` first when `use_best` and the file exists (this branch precedes the divergence fallback to `latest_model.pt`), and also save `model.pt` in that case.
- Imports: add `BestWeightsCallback` to the `from callbacks import (...)` line and `from metrics import MetricRegistry`.
- **User's `load_data()`:** do not replace it. Tell the user to return `(train, val, test)`. For a `random_split`-based loader, the template pattern is `test_size = int(n * test_ratio)`, `val_size = n - train_size - test_size`, `random_split(ds, [train_size, val_size, test_size], generator=...)` with a `test_ratio=0.1` default; with the same seed the train subset is unchanged and only validation shrinks. If the dataset has an official test set, return it as the third item. A loader returning `(train, val)` keeps working through `RunConfig.load_splits()` (no test split).

### config.py

**Action:** Modify existing file

Copy from `$TEMPLATE_DIR/config.py`:
- `TrainingConfig.restore_best_weights: bool = False`, and add `"restore_best_weights"` to `TrainingConfig.HASH_EXEMPT`.
- `RunConfig.metrics: list[str] = field(default_factory=list)`, plus its validation in `__post_init__` (must be a list; each entry a `MetricRegistry.BUILTIN` name or contain a `.`).
- New method `RunConfig.load_splits()` (returns `(train, val, test)`; `test = None` for a 2-tuple; other lengths raise `ValueError`).
- `OptimizeConfig._create_sampler`: construct the sampler inside `warnings.catch_warnings()` ignoring `optuna.exceptions.ExperimentalWarning`. Add `import warnings`.
- New methods `OptimizeConfig.trial_run_config(base_config, params, project)` and `OptimizeConfig.params_of(frozen_trial)` (`optuna.trial.FixedTrial`).

### provenance.py

**Action:** Modify existing file

- In `compute_config_hash`, add `config_dict.pop('metrics', None)` next to the `_frozen` pop (before `_normalize_training_config`). **Required:** without it, every existing run's hash changes once `RunConfig` has the `metrics` field, and `--resume` refuses old checkpoints. `restore_best_weights` is covered by `TrainingConfig.HASH_EXEMPT`.

### callbacks.py

**Action:** Modify existing file

- Append `BestWeightsCallback` (priority 93) from `$TEMPLATE_DIR/callbacks.py`. It writes `{"epoch", "val_loss", "model_state_dict"}` atomically on each finite `val_loss` improvement, reloads its best value on resume, and deletes a stale file on a fresh run. Keep the user's custom callbacks.

### pruner.py

**Action:** Modify existing file

Copy from `$TEMPLATE_DIR/pruner.py` (module functions `_average_ranks` and `spearman`, and the whole `PFLPruner` class; `BasePruner` is unchanged). The decision rule changes completely:
- `PFLPruner.__init__(n_startup_trials=10, n_warmup_epochs=5, top_k=10, target_epoch=None, rank_rho_min=0.8, min_rank_trials=5)`. The `n_warmup_epochs` default drops from 10 to 5 and is now only a hard minimum. Existing kwargs keep working.
- State: `self._top: List[Tuple[float, float, Dict[int, List[float]]]]` holds `(final loss, predicted final loss, {seed: curve})` of the top-k completed trials, and `self._completed_curves` holds `{seed: curve}` of every completed trial with finite values (the rank-check pool). `top_pairs` becomes a read-only property returning `[(final loss, predicted final loss), ...]`. `sync_with_study` resets both lists and rebuilds them from the stored `pruner_seed_curves` user attributes.
- `_check_and_insert` is replaced by `_record_completed(trial)` (called from `sync_with_study` and `complete_trial`): non-finite trials enter neither pool; finite ones join `_completed_curves` and, when their final loss qualifies, `_top` via `_insert_pair(final_loss, pfl, curves)`. `_compute_trial_metrics` returns the mean last loss and mean predicted final loss over reported seeds.
- New `rank_reliability(seed, epoch)`: Spearman correlation (`spearman`, average ranks for ties) over completed trials between the seed's value after `epoch` epochs and its final value; `NaN` with fewer than `min_rank_trials` trials that ran past that epoch.
- `_should_prune_trial`: (1) prune on a non-finite latest value; (2) no pruning before `n_startup_trials` completed trials, at or before epoch `n_warmup_epochs`, or with an empty `_top`; (3) no pruning unless `rank_reliability(seed being trained, current epoch) >= rank_rho_min`; (4) prune when the trial's mean latest value over its reported seeds is greater than every top-k trial's mean value at the same epochs of the same seeds. Nothing is extrapolated.
- **If user code assigns `pruner.top_pairs = ...`** (tests, custom pruners), change it to record completed trials through `complete_trial` / `_record_completed`, since `top_pairs` is now read-only and the decision needs full curves. **If the user subclassed `PFLPruner`** and overrode `_check_and_insert` or relied on predicted-loss pruning, port the override onto `_record_completed` and tell the user the decision no longer uses the prediction.
- Why: in an offline replay of three no-pruning HPO studies on real GPU runs (template SPlus + ExpHyperbolicLR MLP 40 × 50, AdamW + cosine MLP 40 × 50, FashionMNIST CNN 16 × 15; 2 seeds each), pruning on extrapolated values cut true top-3 trials (all 3 in the template study with `n_startup_trials 5 / top_k 3` and a 30% warmup) while the same-epoch rule cut none and was never worse across 7 settings × 3 studies. The epoch where the ranking settles varies by problem (Spearman at epoch 5: 0.15 / 0.85 / 0.22), so a rank check replaces a fixed warmup fraction.

### metrics.py

**Action:** Modify existing file

- Add `AccuracyMetric` (`name = "accuracy"`) and register it in `MetricRegistry.BUILTIN`.

### cli.py / main.py

**Action:** Modify existing files

Copy from `$TEMPLATE_DIR/cli.py`:
- `train`: `ds_train, ds_val, _ = base_config.load_splits()`; the HPO objective builds the trial config with `opt_config.trial_run_config(base_config, params, project=f"{base_config.project}_Opt")`. Same two changes in `main.py`.
- `preflight` check 4: use `load_splits()`, include `test=N` in the detail, and add the `Held-out test split` WARN when the test split is `None`.
- `hpo_report`: the `_trial_seed_values(trial, db, objective)` helper, `seed_std` / `n_seeds` in `top_k` rows, the `notes` list (importance unavailable with the error, importance with fewer than 30 trials, best vs runner-up < 2 SE, optimistic best value), and the `seed std (n)` column + `Caveats` block in `_render_hpo_report`. The importance block must record the exception (`importance_error`) instead of silently passing: without scikit-learn, fANOVA raises `ImportError` and the old code always showed no importances. The boundary check measures the 5% margin in log space when the parameter has `log: true` and a positive lower bound (`to_axis = math.log`), linear otherwise; the linear margin flagged e.g. `min_lr = 6.7e-6` as "at the LOWER boundary" of `[1e-7, 1e-3]`. Add `import math`.
- New `_render_eval(result, title)`, new commands `evaluate` and `hpo-finalize` (`@app.command("hpo-finalize")`); replace the body of `analyze` with the template version (calls `evaluate_group(..., split="val", seeds=[seed])`).
- Every `--json` branch (`_render_preflight_results`, `hpo_report`, `evaluate`, `hpo_finalize`) prints with `typer.echo(json_lib.dumps(...))`, not `console.print`. Rich markup treats `[N]` in group names as a tag and strips it, and wraps long lines, which corrupts the JSON.
- Escape group names in rich text output with `rich.markup.escape` (`from rich.markup import escape`).

### analyze.py

**Action:** Modify existing file (if the project still has the template's `analyze.py`)

- Replace `test_model` with `predict(model, dataset, device, batch_size)` (iterates a `DataLoader`; the old code iterated the dataset directly) and evaluate with `config.load_splits()` + `evaluate_model(...)` using the config's criterion and metrics. Remove the unused `torch.nn.functional` / `beaupy` / `load_data` imports. If the user has added their own analysis below, keep it and only switch the data/evaluation lines.

### recipes

- `recipes/regression/data.py`: copy from `$TEMPLATE_DIR` unless the user modified it (`test_ratio=0.1`, three-way split).
- `recipes/classification/data.py`: copy from `$TEMPLATE_DIR` unless modified (returns the FashionMNIST `train=False` set as test).
- `recipes/*/config.yaml`: add `metrics: [mae, r2]` (regression) / `metrics: [accuracy]` (classification).

### configs

- `configs/run_template.yaml`: add `metrics: []` and, in `training_config`, `restore_best_weights: false`. Change the SPlus defaults `optimizer_config.lr` from `1.e-3` to `3.e-1` and `scheduler_config.upper_bound` from 250 to 400 (on the template regression task, lr 1e-3 trained to val 0.74 with R² about 0; lr 0.3 gave 0.0085 ± 0.0016 on 5 fresh seeds, R² 0.984).
- `configs/optimize_template.yaml`: sampler `kwargs: {multivariate: true, group: true, constant_liar: true}`; PFL kwargs `n_startup_trials: 10`, `n_warmup_epochs: 5`, `top_k: 10`, `rank_rho_min: 0.8`, with `min_rank_trials: 5` and `target_epoch` commented out. Search space: `layers` `[3, 5]` → `[2, 5]`, `lr` `[1e-3, 1e-2]` → `[1e-2, 1.0]` (log; the old range pinned the best `lr` at 1e-2 with R² 0.08), and remove the `scheduler_config.upper_bound` entry: it is fixed in the run config (400). Its fANOVA importance was 0.001 and 0.000 in the two wide-`lr` studies, so it is schedule geometry, not a tuning target.
- **User run configs:** no change required. Suggest a `metrics:` list for the task. If the user's config still has the old template SPlus defaults (`lr: 1.e-3`, `upper_bound: 250`) and the model barely trains, point them to the new defaults; do not change their values silently, since that changes the group name and results.
- **User optimize configs:** suggest the three TPE kwargs and `rank_rho_min: 0.8`. Keep `n_warmup_epochs` small (5, or 2–3 for a 10-epoch HPO); a large warmup chosen for the old fit (e.g. 30% of epochs) is no longer needed, because the rank check decides when pruning is reliable. If the user searches `upper_bound`, suggest fixing it in the run config instead for new studies. Do not change a running study's sampler or pruner settings mid-study.

### Dependencies

- `requirements.txt`: add `scikit-learn` with its dependencies `scipy`, `joblib`, `threadpoolctl` (versions from `$TEMPLATE_DIR/requirements.txt`). `install_requirements.sh`: add `scikit-learn`. Optuna's fANOVA parameter importance (`hpo-report`) needs it.

### Other user code

- Anything that unpacks `train, val = load_data()` or `config.load_data()` (scripts, notebooks, tests) breaks once the data function returns three items. Change it to `train, val, _ = config.load_splits()` (works for 2- and 3-tuples).

### Tests

Copy `$TEMPLATE_DIR/tests/test_methodology.py`. Update the `load_data` unpacking in `tests/conftest.py`, `test_checkpoint.py`, `test_pruner.py`, `test_trainer.py`, `test_training_options.py` (`train, val, _ = load_data(...)` or `load_data(...)[:2]`), and copy the extended `test_config_hash_backward_compatible` from `test_training_options.py` (pops `metrics`, checks `restore_best_weights` and `metrics` keep the hash).

### Behavior summary (what users will notice)

- With the built-in regression data (`util.load_data`, `recipes/regression`), the validation split shrinks from 20% to 10% and the other 10% becomes the test split. The train subset is identical. `val_loss` values and HPO results are therefore not directly comparable with earlier runs, and resuming a pre-M14 run continues with the new validation split.
- `predict_final_loss` is exact on noise-free exponential tails and unbiased on real HPO studies; the old fit overestimated the final loss early in training (+195% after 11 of 50 epochs, +61% after 20, for `e^{-0.05t} + 0.1`; up to +276% at epoch 10 on a real AdamW study). `predicted_final_loss` values change.
- PFL pruning no longer uses the prediction: a trial is pruned only when it is worse than every top-k trial at the same epoch of the same seed, and only at epochs that pass the rank check (Spearman ≥ `rank_rho_min` over at least `min_rank_trials` completed trials). Expect no pruning early in a study and pruning that starts at a problem-dependent epoch.
- New TPE defaults (`multivariate`, `group`, `constant_liar`) and pruner defaults (`n_warmup_epochs: 5`, `rank_rho_min: 0.8`) change which trials a new study proposes and prunes.
- The template SPlus defaults change (`lr` 1e-3 → 0.3, `upper_bound` 250 → 400): the unmodified `run_template.yaml` now fits the regression data (val about 0.0085 instead of 0.74) and gets a new group name. The template search space changes to `lr` `[1e-2, 1.0]` and `layers` `[2, 5]`; `upper_bound` is no longer searched (fixed at 400 in the run config).
- `hpo-report` boundary warnings for `log: true` parameters use a log-space 5% margin, so values that are far from a bound on a log scale (e.g. `min_lr = 6.7e-6` in `[1e-7, 1e-3]`) are no longer flagged.
- `hpo-report` shows parameter importances once scikit-learn is installed, and a caveat with the error when it cannot compute them.
- `metrics:` adds `val_<name>` columns to `metrics.csv` and W&B.
- With `restore_best_weights: true` or `objective: best`, `model.pt` is the lowest-`val_loss` epoch (previously always the last epoch) and each seed directory gains `best_weights.pt`.
- `cli analyze` reports the config's criterion and metrics with per-sample weighting (previously MSE averaged over batches), so its number now matches `val_loss`.
- New commands: `evaluate` (per-seed + mean ± std + 95% CI on a split, default test) and `hpo-finalize` (fresh-seed re-training of the top-k trials into `<project>_Final`, selection on val, test report). `hpo-report` shows seed std and caveats. `preflight` WARNs when there is no test split.
- `--json` output is valid JSON for group names containing `[N]`.
- Existing runs keep their config hash and group name.

---

## M15: Metric objectives, seed-robust selection, CV finalize (v15 → current)

**Detect:** Any of these returns zero in the user's project but non-zero in `$TEMPLATE_DIR`:
- `grep -c "greater_is_better" metrics.py`
- `grep -c "def monitor_mode" config.py`
- `grep -c "def aggregate_seeds" util.py`
- `grep -c "def get_values" checkpoint.py`
- `grep -c "cv_folds" util.py`
- `grep -c "class TrialSeededSampler" config.py`

Monitors, early stopping, `best.pt`, best-epoch weights, the HPO objective and the pruner can now use any configured validation metric (`val_<name>`) in its own direction. The trial value can penalize seed-fragile configurations, and `hpo-finalize` evaluates only the selected trial on test and can score candidates by K-fold cross-validation. The template optimizer does not change (SPlus + ExpHyperbolicLR); AdamW + cosine is documented as an alternative. With default settings (`monitor: val_loss`, `metric: val_loss`, `seed_aggregate: mean`) training and trial values are unchanged.

### metrics.py

**Action:** Modify existing file

Copy from `$TEMPLATE_DIR/metrics.py`:
- `Metric.greater_is_better: bool = False`; `R2Metric` and `AccuracyMetric` set it to `True`.
- `MetricRegistry.monitor_mode(monitor)`: `"min"` for `val_loss`, the metric's direction for `val_<name>`, `ValueError` listing the available monitors otherwise.
- Module function `monitor_value(monitor, val_loss, metrics)`.
- **User metrics:** add `greater_is_better = True` to every custom `Metric` subclass that should be maximized (scores, accuracies, correlations). Without it, the class defaults to "lower is better", and using it as a monitor or HPO metric optimizes the wrong way.

### config.py

**Action:** Modify existing file

Copy from `$TEMPLATE_DIR/config.py`:
- Remove the module-level `SUPPORTED_MONITORS` and its checks in `RunConfig.__post_init__` and `OptimizeConfig.__post_init__`.
- `RunConfig.__post_init__`: resolve the direction of `monitor` and `checkpoint_config.monitor` with `MetricRegistry(self.metrics).monitor_mode(...)` (`val_loss` is always `min`) and raise `ValueError` when `early_stopping_config.mode` (only if early stopping is enabled) or `checkpoint_config.mode` contradicts it.
- New property `RunConfig.monitor_mode`.
- `OptimizeConfig`: new field `seed_aggregate: str = "mean"` and class attribute `SEED_AGGREGATES = ("mean", "mean_std", "worst")`; `__post_init__` accepts `metric` of the form `val_loss` / `val_<name>` (the run config check happens in `run()`), validates `seed_aggregate`, and no longer rejects `PFLPruner` with `direction: maximize`.
- New method `OptimizeConfig.run_kwargs()` returning `{"objective", "metric", "direction", "seed_aggregate"}`.
- New class `TrialSeededSampler(optuna.samplers.BaseSampler)` (copy from `$TEMPLATE_DIR/config.py`): delegates `before_trial`, `infer_relative_search_space`, `sample_relative`, `sample_independent`, `after_trial` to a per-trial copy of the configured sampler built with `seed = base_seed + trial.number`; `reseed_rng` is a no-op. `OptimizeConfig._create_sampler()` (no arguments) wraps every sampler that accepts `seed` in it (base seed: `sampler.kwargs.seed` if set, else the top-level `seed`). Remove `OptimizeConfig._existing_trial_count` and the `seed_offset` argument; `create_study` calls `self._create_sampler()`. Reason: the trial-count offset gave every worker started on the same study the same seed (two processes, 12 trials: 7 distinct proposals), while trial numbers are unique across workers.

### checkpoint.py

**Action:** Modify existing file

- `CheckpointManager.maybe_save(..., monitor_value=None)`: `best.pt` compares `monitor_value` (falls back to `val_loss`).
- Replace `SeedManifest.get_mean(key)` with `SeedManifest.get_values(key)` (per-seed list from each seed's `metrics`; `final_val_loss` / `best_val_loss` fall back to the entry's `val_loss` for seeds written by older versions; otherwise NaN). **If user code calls `get_mean`**, replace it with `get_values` and aggregate explicitly (`util.aggregate_seeds`); `get_mean` returned 0.0 for an empty manifest, which looked like a perfect trial.

### callbacks.py

**Action:** Modify existing file

Copy from `$TEMPLATE_DIR/callbacks.py`:
- `EarlyStoppingCallback.__init__(..., monitor="val_loss")`; `on_val_end` uses `monitor_value(self.monitor, val_loss, metrics)`.
- `PrunerCallback.__init__(..., monitor="val_loss", maximize=False)`: `trial.report` gets the raw monitor value; template pruners get `-value` when maximizing and `inf` when `val_loss` is non-finite.
- `CheckpointCallback`: pass `monitor_value=monitor_value(manager.monitor, val_loss, metrics)` to `maybe_save`.
- `BestWeightsCallback.__init__(save_path, resume=False, monitor="val_loss", mode="min")`: saves `{"epoch", "monitor", "value", "val_loss", "model_state_dict"}`; on resume it reloads only a file written for the same monitor, otherwise deletes it.
- Keep the user's custom callbacks. A custom callback that reads `val_loss` as "the" monitored value keeps working for `monitor: val_loss`; port it to `monitor_value` if the user wants it to follow a metric monitor.

### util.py

**Action:** Modify existing file. Do NOT overwrite the user's `load_data()`.

Copy from `$TEMPLATE_DIR/util.py`:
- New `csv_column(csv_path, column)`, `final_and_best(values, mode)`, `aggregate_seeds(values, mode, how)`, `_cv_folds(ds_train, ds_val, k, seed)`, `_seed_spread(values, mode)`, `UNSTABLE_SPREAD`, `_evaluate_saved(project, group, seed, dataset, device)`, `_summarize_results(per_unit)`.
- `run(..., objective="final", metric=None, direction=None, seed_aggregate="mean")`:
  - `metric = metric or run_config.monitor`; `mode = MetricRegistry(run_config.metrics).monitor_mode(metric)`; raise `ValueError` if `direction` contradicts `mode`;
  - pass `monitor=run_config.monitor` to `EarlyStoppingCallback`, `monitor=metric, maximize=mode == "max"` to `PrunerCallback`, and `monitor=metric, mode=mode` to `BestWeightsCallback`;
  - per seed, `manifest.mark_complete(seed, val_loss, metrics={"best_val_loss": ..., f"final_{metric}": ..., f"best_{metric}": ...})` from `metrics.csv` (`csv_column` + `final_and_best`); a diverged seed records the worst value;
  - return `aggregate_seeds(manifest.get_values(f"{objective}_{metric}"), mode, seed_aggregate)`.
- `evaluate_group`: use `_evaluate_saved` / `_summarize_results` (same output format).
- `finalize_study(..., cv_folds=0)`: replace with the template version (ranks trials in the study direction, scores with `opt_config.run_kwargs()` / `aggregate_seeds`, sign-normalized `optimism`, `seed_spread` / `unstable`, test only for the selected trial, K-fold mode). **If the user parses the finalize JSON**, update it: `candidates[*].val_mean` and `candidates[*].test` are gone; use `val_score`, `groups` (list) and the top-level `selected_test`.

### pruner.py

**Action:** None required. `PFLPruner` minimizes whatever it is given; maximize support comes from `PrunerCallback` negating the value.

### cli.py / main.py

**Action:** Modify existing files

- HPO objective in both: `run(trial_config, dl_train, dl_val, group_name=..., trial=trial, pruner=pruner, **opt_config.run_kwargs())` (replaces `objective=opt_config.objective`).
- `hpo_report`: sort completed trials with `reverse=` for a `maximize` study, read per-seed values with `SeedManifest(group_path).get_values(f"{opt.objective}_{opt.metric}")` (`final_val_loss` without `--opt-config`) in `_trial_seed_values(trial, db, key)`, and take the absolute best-vs-runner-up gap.
- `hpo_finalize`: new `--cv-folds` option passed to `finalize_study(cv_folds=...)`; replace the table renderer with the template version (columns `trial`, `HPO value`, `val (mean ± std)`, `val score`, `optimism`, `worst-seed spread`; the selected trial's test summary printed below).

### configs

- `configs/run_template.yaml`: no change in M15. The template default stays SPlus + ExpHyperbolicLR with the M14 values (`lr: 3.e-1`, `eps: 1.e-10`, `total_steps: 50`, `upper_bound: 400` fixed, `min_lr: 1.e-5`).
- `configs/optimize_template.yaml`: add `seed_aggregate: mean`; the `objective` comment is generalized ("last-epoch value" / "best value per seed"). The search space is unchanged from M14 (`lr` `[1e-2, 1.0]` and `min_lr` `[1e-7, 1e-4]` log, `nodes` `{32, 64, 128}`, `layers` `[2, 5]`, no `upper_bound`).
- **AdamW + cosine alternative (documentation only).** `docs/04_hpo.md` now documents AdamW (`lr: 1e-2`, `weight_decay: 1e-2`) + `CosineAnnealingLR` (`T_max` = `epochs`, `eta_min: 1e-6`; search `lr` `[1e-4, 1e-1]`, `eta_min` `[1e-7, 1e-4]`) for fixed-horizon runs and small regression problems. On the template regression task, with HPO and final training both at 50 epochs, it reached the noise floor with about 30× smaller seed spread than SPlus; that is cosine's best case on a toy task, and runs with HPO shorter than final training were not measured.
- **Never silently change a user's optimizer or scheduler.** Keep whatever the user's run/optimize configs use; the search space must stay matched to the optimizer (an AdamW `lr` range on SPlus, or vice versa, wastes the study). Mention the alternative and offer an equal-budget comparison on their task (one HPO study per optimizer, then `hpo-finalize` with the same `--seeds`) only if relevant. If they switch, change `optimizer`, `optimizer_config`, `scheduler`, `scheduler_config` and the optimize-config search space together, and start a new `study_name`.
- **User run configs:** configs with `monitor: val_loss` keep working. A config with early stopping enabled whose `mode` contradicts its monitor (e.g. `mode: max` with `val_loss`), or a `checkpoint_config.mode` that contradicts `checkpoint_config.monitor`, now fails to load; fix the mode.
- **User optimize configs:** to optimize a metric, set `metric: val_<name>` and the matching `direction` (e.g. `val_r2` + `maximize`) and make sure the run config lists the metric in `metrics:`. Suggest `seed_aggregate: mean_std` when the HPO uses 2+ seeds per trial and seed variance is large.

### Tests

Copy the new test functions from `$TEMPLATE_DIR/tests/test_methodology.py` (`test_finalize_maximize_metric_with_cv`, `test_cv_folds_partition_train_and_val`, `test_aggregate_seeds`, `test_aggregate_seeds_diverged_is_worst`, `test_seed_spread_flags_fragile_configs`, `test_monitor_validation`, `test_run_maximize_metric_objective`, `test_pruner_callback_negates_maximize_metric`) and the updated monitor/metric validation tests in `tests/test_config.py` and `tests/test_pruner.py`. Replace any `get_mean` use in user tests with `get_values`.

### Behavior summary (what users will notice)

- `monitor`, `checkpoint_config.monitor` and the HPO `metric` accept `val_<name>` of a configured metric (e.g. `val_r2` with `mode: max` / `direction: maximize`); contradicting modes or directions raise `ValueError`.
- `PFLPruner` works for `maximize` studies; `hpo-report` sorts by the study direction.
- `seed_aggregate: mean_std | worst` lets the trial value penalize seed-fragile configurations; the default `mean` keeps trial values as before.
- `hpo-finalize` evaluates only the selected trial on the test split, reports `val_score`, sign-normalized `optimism`, `seed_spread` and `UNSTABLE` flags, and supports `--cv-folds K`. Its JSON keys changed.
- `best_weights.pt` files written by M14 (without a `monitor` key) are treated as `val_loss` files and reused on `--resume` when the monitor is `val_loss`.
- `docs/04_hpo.md` documents AdamW + cosine as an alternative to the SPlus + ExpHyperbolicLR default; the template configs keep SPlus.

---

## How to Apply Migrations to a Real Project

For projects that forked or diverged significantly from the template (custom `util.py`, custom callbacks, etc.):

1. Do NOT overwrite `util.py` wholesale — the user likely has custom `load_data()`, analysis functions, and other logic.
2. Do apply targeted edits to `config.py` (add fields, add methods).
3. Do append new callbacks to `callbacks.py` — do not remove existing custom ones.
4. Do add new CLI commands to `cli.py` by appending, not replacing.
5. Do add the `data:` field to all YAML run configs.
6. Do update imports in `util.py` and wire new callbacks into `run()`.
7. **Do remove inline logging from Trainer** — if the user's Trainer has its own CSV writing, `tqdm.write`, or `wandb.log` calls, these MUST be removed when migrating to callback-based logging (M6+). The callback system replaces all inline logging. Leaving both causes duplicate output, CSV corruption, or missing columns.

### Divergence handling

If the user has heavily modified a file:
1. Read both the user's version and the corresponding file in `$TEMPLATE_DIR`.
2. Identify which template changes are absent from the user's version.
3. Apply only the missing changes, preserving the user's customizations.
4. Verify with `pytest` and the `preflight` command after migration.
