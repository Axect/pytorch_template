---
title: Configuration Deep Dive
nav_order: 2
---

# Configuration Deep Dive

The configuration system is the backbone of reproducible research. Every experiment is fully described by one or two YAML files, and `RunConfig` enforces correctness before a single training step runs.

---

## The Three Tiers of Validation

`RunConfig` validates your config in three distinct stages, each catching a different class of error.

### Tier 1: Structural (in `__post_init__`)

Runs immediately when the dataclass is constructed — before any imports, before any hardware is checked. It catches obviously malformed configs:

- `epochs > 0`, `batch_size > 0`, `seeds` is non-empty
- `net`, `optimizer`, `scheduler`, and `data` must be in `module.Class` (dot-separated) format
- If early stopping is enabled: `patience > 0`, `mode` is `"min"` or `"max"`

After Tier 1 passes, the config is **frozen**. Any attempt to mutate a field raises `AttributeError` — use `with_overrides()` instead.

### Tier 2: Runtime (`validate_for_execution()`)

Call this just before training begins. It verifies that the environment can actually run the config:

- If `device` starts with `"cuda"`, checks that `torch.cuda.is_available()`
- Attempts `importlib.import_module` for each dotted path (`net`, `optimizer`, `scheduler`, `criterion`, `data`) and confirms the named attribute exists

This separation matters: you can load and inspect configs without a GPU present, only failing at execution time.

### Tier 3: Semantic (`validate_semantics()`)

Returns a list of warning strings (empty = all clear). This tier catches bugs that Tiers 1 and 2 miss — ones that only surface when **values interact**:

- `optimizer_config.lr` must be positive
- `seeds` must be unique (duplicate seeds waste compute by running identical experiments)
- For `ExpHyperbolicLRScheduler` / `HyperbolicLRScheduler`: `upper_bound >= total_steps`
- For `CosineAnnealingLR`: `T_max` should equal `epochs`
- If early stopping is enabled: `patience < epochs` (otherwise early stopping can never trigger)

> **Key insight:** Tier 3 catches the bugs that Tiers 1 and 2 miss — the ones that only matter when components interact. A config where `patience = 100` and `epochs = 50` is structurally valid and importable, but logically broken.

---

## RunConfig Fields

All fields are required unless a default is shown.

| Field | Type | Default | Controls |
|---|---|---|---|
| `project` | `str` | — | W&B project name; also names the SQLite DB for HPO |
| `device` | `str` | — | `"cpu"`, `"cuda:0"`, etc. |
| `seeds` | `list[int]` | — | One training run per seed; results are averaged |
| `net` | `str` | — | `module.ClassName` of the model class |
| `optimizer` | `str` | — | `module.ClassName` of the optimizer |
| `scheduler` | `str` | — | `module.ClassName` of the LR scheduler |
| `epochs` | `int` | — | Total training epochs per seed |
| `batch_size` | `int` | — | Dataloader batch size |
| `net_config` | `dict` | — | Kwargs forwarded to the model constructor |
| `optimizer_config` | `dict` | — | Kwargs forwarded to the optimizer (e.g., `lr`) |
| `scheduler_config` | `dict` | — | Kwargs forwarded to the scheduler |
| `criterion` | `str` | `"torch.nn.MSELoss"` | Loss function, in `module.ClassName` format |
| `criterion_config` | `dict` | `{}` | Kwargs forwarded to the criterion constructor |
| `data` | `str` | `"util.load_data"` | `module.function` path for the data loader function |
| `early_stopping_config` | `EarlyStoppingConfig` | disabled | Early stopping settings (see below) |
| `checkpoint_config` | `CheckpointConfig` | disabled | Checkpoint saving settings (see below) |
| `monitor` | `str` | `"val_loss"` | What early stopping tracks and the default HPO `metric`: `val_loss` or `val_<name>` of a metric in `metrics:` (e.g. `val_r2`). Its direction comes from the metric (`r2`, `accuracy`: higher is better) |
| `wandb` | `bool` | `True` | W&B logging on/off (terminal TUI logging is always on) |
| `training_config` | `TrainingConfig` | plain fp32 loop | Training-loop options (see below) |
| `metrics` | `list[str]` | `[]` | Extra validation metrics, logged every epoch as `val_<name>`: built-ins `mse`, `mae`, `r2`, `accuracy`, or a `module.Class` path to a `metrics.Metric` subclass. Unknown names are rejected at load time. Logging only; excluded from the config hash |

**`EarlyStoppingConfig` sub-fields:** `enabled` (bool, default `False`), `patience` (int, default `10`), `mode` (`"min"`/`"max"`, default `"min"`), `min_delta` (float, default `0.0001`; relative to `|best|`).

**`CheckpointConfig` sub-fields:** `enabled` (bool, default `False`), `save_every_n_epochs` (int, default `10`), `keep_last_k` (int, default `3`), `save_best` (bool, default `True`), `monitor` (str, default `"val_loss"`; `val_loss` or `val_<name>` of a configured metric, selects `best.pt`), `mode` (`"min"`/`"max"`, default `"min"`).

**Monitor validation.** `monitor` and `checkpoint_config.monitor` must be `val_loss` or `val_<name>` of a metric listed in `metrics:`; anything else raises `ValueError` listing the available monitors. Each metric declares its direction (`Metric.greater_is_better`: `True` for `r2` and `accuracy`, `False` for `mse` and `mae`), and `early_stopping_config.mode` (when early stopping is enabled) and `checkpoint_config.mode` must match it: `monitor: val_r2` needs `mode: max`. `RunConfig.monitor_mode` returns `"min"` or `"max"` for `monitor`. The former `SUPPORTED_MONITORS` constant is gone.

```yaml
metrics: [mae, r2]
monitor: val_r2              # early stopping and the default HPO metric
early_stopping_config:
  enabled: true
  mode: max                  # must match r2 (higher is better)
```

**`TrainingConfig` sub-fields** (every default reproduces the plain loop bit-for-bit):

| Field | Default | Effect |
|---|---|---|
| `grad_clip_norm` | `null` | Clip the total gradient L2 norm before each optimizer step. The recorded/logged `max_grad_norm` is the norm *before* clipping |
| `grad_accum_steps` | `1` | Accumulate gradients over k micro-batches per optimizer step. The loss is divided by the true group size, so an incomplete last group is weighted correctly. The scheduler still steps once per epoch |
| `amp` | `none` | `bf16` or `fp16` autocast for forward + loss (train and val). `fp16` uses a `torch.amp.GradScaler`, whose state is saved in every checkpoint and restored on `--resume` |
| `exclude_bias_norm_from_weight_decay` | `false` | Parameters with `ndim < 2` (biases, norm scales) get `weight_decay: 0`; the rest keep the configured or optimizer-default `weight_decay` (e.g. AdamW's `1e-2`) |
| `compile` | `false` | `model.compile()` (in place; `state_dict` keys unchanged) |
| `num_workers` | `0` | DataLoader workers (seeded per worker from torch's RNG) |
| `pin_memory` | `null` | `null` = pin when `device` is CUDA |
| `deterministic` | `false` | `torch.use_deterministic_algorithms(True, warn_only=True)` |
| `fast_tensor_loader` | `true` | For `TensorDataset`s (and `Subset`s of them) with `num_workers: 0`, gather each batch with one index op instead of per-sample Python. It produces the same batches and the same RNG consumption as `DataLoader` |
| `restore_best_weights` | `false` | Write `model.pt` from the best epoch by `monitor` (lowest `val_loss` by default; the study `metric` in an HPO trial) instead of the last one. `BestWeightsCallback` keeps those weights in `best_weights.pt` during training (atomic writes, kept across `--resume`). Implied by HPO `objective: best`, so the saved model matches the reported value. Takes precedence over the divergence fallback to `latest_model.pt` |

**Resume compatibility.** The fields that do not change the optimization trajectory (`compile`, `num_workers`, `pin_memory`, `deterministic`, `fast_tensor_loader`, `restore_best_weights`) are excluded from the config hash, and so is the top-level `metrics` list. When the remaining fields are at their defaults, the whole section is excluded. Configs written before `training_config` or `metrics` existed therefore keep their hash and remain resumable. Non-default optimization-relevant fields are also appended to the group name (e.g. `_gc_1.0000e+00_amp_bf16`), so such a run is not mistaken for an already-completed one.

### Frozen configs and `with_overrides()`

After `__post_init__`, the config is immutable. To create a variant (e.g., for HPO trial overrides):

```python
hpo_config = base_config.with_overrides(
    epochs=10,
    optimizer_config={"lr": trial_lr},
)
```

`with_overrides()` does a **deep merge** for dict fields: keys you specify are updated, keys you omit are preserved. It then constructs and returns a new validated `RunConfig`.

---

## The `data` Field — Pluggable Data Loading

The `data` field specifies a `module.function` path that `RunConfig.load_data()` will resolve and call via `importlib`. The function returns `(train_dataset, val_dataset, test_dataset)`, or `(train_dataset, val_dataset)` when there is no held-out test set.

`RunConfig.load_splits()` wraps it and always returns three items: `(train, val, test)`, with `test = None` for a two-item return (any other length raises `ValueError`). Training, early stopping, checkpoints, pruning, and HPO only see train and val. The test split is reserved for the final, one-time evaluation of an already-selected model (`cli evaluate --split test`, `cli hpo-finalize`), because the validation loss has been used to make decisions and is therefore an optimistic estimate.

The built-in `util.load_data` and `recipes.regression.data.load_data` take `split_ratio=0.8` and `test_ratio=0.1`, so the split is 80/10/10. The train subset is the same as in the former 80/20 two-way split (same `seed`), and the validation set shrinks from 20% to 10%. `recipes.classification.data.load_data` keeps its 80/20 train/val split of the FashionMNIST training set and returns the official FashionMNIST test set as the test split.

Before this field existed, switching datasets required editing `cli.py` or `util.py` directly. Now it is a single YAML line:

```yaml
# Default: use the built-in synthetic regression dataset
data: util.load_data

# Use a recipe's dataset
data: recipes.regression.data.load_data

# Use a project-specific custom loader
data: my_project.data.load_custom_data
```

The resolution chain is:

```python
module_name, func_name = self.data.rsplit(".", 1)
module = importlib.import_module(module_name)
load_fn = getattr(module, func_name)
return load_fn()
```

Tier 2 validation (`validate_for_execution`) will catch any `ImportError` or missing attribute before training begins, so typos in the path fail fast with a clear error message.

> **Key insight:** Before this field, every project had to edit `cli.py` to change datasets. Now it is one YAML line. Your experiment YAML is fully self-describing — another researcher can reproduce your exact data pipeline just from the config file.

---

## OptimizeConfig

`OptimizeConfig` is loaded from a separate `opt.yaml` file and drives Optuna HPO.

```yaml
study_name: Optimize_Template
trials: 20
seed: 42
metric: val_loss        # 'val_loss' or 'val_<name>' of a run-config metric (e.g. val_r2)
direction: minimize     # must match the metric: maximize for val_r2 / val_accuracy
objective: final        # 'final' (last epoch) or 'best' (best epoch per seed)
seed_aggregate: mean    # 'mean' (default), 'mean_std' or 'worst'

sampler:
  name: optuna.samplers.TPESampler
  kwargs:                 # forwarded to the sampler constructor
    multivariate: true    # model parameter interactions (e.g. lr x scheduler)
    group: true           # needed with multivariate for conditional spaces
    constant_liar: true   # parallel workers: avoid proposing the same point
    # n_startup_trials: 10

pruner:
  name: pruner.PFLPruner
  kwargs:
    n_startup_trials: 10
    n_warmup_epochs: 5    # hard minimum; the rank check decides when pruning is reliable
    top_k: 10             # prune only trials worse than all top-k at the same epoch/seed
    rank_rho_min: 0.8     # Spearman(value at this epoch, final value) over completed trials
    # min_rank_trials: 5  # completed trials needed for the rank check
    # target_epoch: 50    # reported predicted final loss horizon (default: run config epochs)

search_space:
  net_config:
    nodes:
      type: categorical
      choices: [32, 64, 128]
    layers:
      type: int
      min: 2
      max: 5
  optimizer_config:
    lr:
      type: float
      min: 1.e-2
      max: 1.e+0
      log: true        # log-uniform sampling — essential for learning rates
  scheduler_config:
    # upper_bound is not searched: the run config fixes it (400)
    min_lr:
      type: float
      min: 1.e-7
      max: 1.e-4
      log: true
```

**`search_space` structure:** Top-level keys (`net_config`, `optimizer_config`, `scheduler_config`) map to the corresponding `RunConfig` dict fields. Each parameter entry has a `type` (`int`, `float`, or `categorical`) plus range bounds or `choices`. Float parameters support `log: true` for log-uniform sampling, which is strongly recommended for learning rates and regularization coefficients. The template search space matches the template's default optimizer, SPlus + ExpHyperbolicLR (`run_template.yaml`: `lr: 0.3`, `eps: 1e-10`, `total_steps: 50`, `upper_bound: 400`, `min_lr: 1e-5`). The ranges come from HPO studies on the template's regression task: with the earlier `lr` range `[1e-3, 1e-2]` the best trial sat at the upper edge with R² 0.08 (see [Chapter 4](04_hpo.html#splus-wide-lr-range-is-correct)). `upper_bound` is schedule geometry and is fixed in the run config, not searched: in the two studies with wide `lr` ranges its fANOVA importance was 0.001 and 0.000 (versus 0.73 and 0.74 for `lr`). For the documented alternative AdamW + `CosineAnnealingLR`, search `lr` in `[1e-4, 1e-1]` and `eta_min` in `[1e-7, 1e-4]` (log) and keep `T_max` equal to `epochs` (see [Chapter 4](04_hpo.html#alternative-adamw--cosine)).

**Sampler:** Any `optuna.samplers.*` class. `TPESampler` (Tree-structured Parzen Estimator) is the default and appropriate for most use cases. The template enables `multivariate` and `group` (joint modelling of interacting parameters such as `lr` and `min_lr`, including conditional spaces) and `constant_liar` (several workers sharing one storage do not propose the same point while trials are running); Optuna's `ExperimentalWarning` for these flags is suppressed. `GridSampler` is also supported — when selected, `OptimizeConfig` automatically constructs the grid from `categorical` entries in the search space. Seeding is per trial: samplers that take a `seed` are wrapped in `config.TrialSeededSampler`, which runs a fresh copy of the sampler for every trial seeded with `seed + trial.number` (the top-level `seed`, or `sampler.kwargs.seed` when set). Trial numbers come from the storage, so a new study with the same seed reproduces its proposals, a restarted study (`load_if_exists`) continues with new seeds instead of replaying its first run, and parallel workers sharing one storage never draw the same random proposals. (With one seeded sampler per process, two workers started together drew identical startup proposals: 12 trials from two processes gave 7 distinct values; with per-trial seeds, 12.)

**Objective (`metric`, `direction`, `objective`, `seed_aggregate`):** `metric` is `val_loss` or `val_<name>`; `OptimizeConfig` only checks the form, and `run()` checks that the run config's `metrics:` produces it and that `direction` matches the metric's own direction (`ValueError` otherwise, e.g. `val_r2` with `minimize`). `objective: final` scores each seed by the metric at its last epoch, `best` by its best epoch. `seed_aggregate` combines the per-seed values into the trial value: `mean`; `mean_std`, the mean shifted by one sample standard deviation towards the worse side, which penalizes configurations whose result depends on the seed; or `worst`, the worst seed. A diverged seed makes the trial the worst possible value. `OptimizeConfig.run_kwargs()` returns these four as keyword arguments for `util.run`, which is how `cli.py` and `main.py` call it. See [Chapter 4](04_hpo.html#objective).

**Pruner:** Optional. If omitted, all trials run to completion. The built-in `PFLPruner` prunes a running trial when its latest value, averaged over the seeds it has reported, is worse than that of every top-k trial at the same epochs of the same seeds, and only at epochs that pass a rank check: over the completed trials, the Spearman correlation between the value at that epoch and the final value must be at least `rank_rho_min` (see [Chapter 4](04_hpo.html#pfl-pruner)). It works for `maximize` studies as well: the pruner sees the negated metric. Only trials whose seeds all finish with a finite loss feed the pruner's state (`complete_trial`); pruned, failed, or diverged (objective worst) trials are dropped via `discard_trial`. Training errors are re-raised as-is. In HPO mode `study.optimize(catch=(RuntimeError,))` records config-dependent failures such as CUDA OOM as `FAIL` trials and keeps going, while programming errors stop the study.

**Trial configs:** `OptimizeConfig.trial_run_config(base_config, params, project)` deep-merges a `suggest_params` dict into the base `RunConfig` (the HPO objective in `cli.py` and `main.py` uses it with `project=f"{base.project}_Opt"`). `OptimizeConfig.params_of(frozen_trial)` rebuilds that dict for a finished trial through `optuna.trial.FixedTrial`, which is how `hpo-finalize` re-creates the top trials.

---

## Config Naming Convention

Configs live under `configs/` and follow this convention:

```
configs/<CONTRIBUTION>_v<VERSION>/<MODEL>_{run,opt,best}.yaml
```

- `<CONTRIBUTION>` — the experiment name or project shorthand (e.g., `SolarFlux`, `WavePredict`)
- `<VERSION>` — integer version, incremented when the search space or architecture changes significantly
- `<MODEL>` — the model or configuration variant being tested

Examples:

```
configs/SolarFlux_v1/MLP_run.yaml       # base run config for HPO
configs/SolarFlux_v1/MLP_opt.yaml       # HPO search space
configs/SolarFlux_v1/MLP_best.yaml      # best config after HPO

configs/WavePredict_v2/HNN_run.yaml
configs/WavePredict_v2/HNN_opt.yaml
configs/WavePredict_v2/HNN_best.yaml
```

This convention makes it immediately clear which phase of the workflow each file belongs to, and version numbers let you track search space evolution without losing old configs.

---

## Config Lifecycle

A complete experiment follows these config states:

```
run.yaml  ──────►  HPO (opt.yaml)  ──────►  hpo-finalize  ──────►  best.yaml
(base)              (search space)           (fresh seeds)           (final run)
```

**`run.yaml` (HPO base):** Sets fixed hyperparameters and HPO-trial settings. Use `epochs: 10` and `seeds: [42]` here — HPO trials should be short and use a single seed to keep compute manageable.

**`opt.yaml` (search space):** Defines what Optuna will vary. Points back to `run.yaml` as the base; trial overrides are merged via `with_overrides()`.

**`hpo-finalize`:** Re-trains the top-k trials of the study with `run.yaml` + each trial's parameters on fresh seeds, selects one on the fresh-seed validation loss, and reports its test loss. No new config file is written; the report lives in `runs/<project>_Final/finalize_<study>.json`.

**`best.yaml` (final run):** Generated after HPO completes. It is `run.yaml` with:
- `epochs` set to the full training budget (e.g., 200)
- `scheduler_config.total_steps` (or `T_max`) updated to match new `epochs`
- `seeds` expanded to the full multi-seed list (e.g., `[89, 231, 928, 814, 269]`)
- `optimizer_config.lr`, `net_config.layers`, and any other searched params set to the selected trial's values

The result is a single file that fully describes a reproducible, optimized experiment — no code changes required. After training it, report `python -m cli evaluate --split test` for its group.
