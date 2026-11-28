# Config Templates Reference

Full annotated YAML templates for each config type. Copy and modify as needed. The templates use the template default optimizer, AdamW + `CosineAnnealingLR`; an SPlus + ExpHyperbolicLR alternative is at the end. Do not switch an existing project's optimizer without the user's agreement.

---

## Regression: run.yaml (HPO Base)

```yaml
# ── Project Identification ──
project: <PROJECT>_v<VERSION>_<MODEL>    # e.g., SolarFlux_v0.3_FluxNet
device: cuda:0                            # cuda:N or cpu

# ── Model ──
net: <module.ClassName>                   # e.g., model.MLP, recipes.regression.model.MLP
net_config:
  nodes: 64                               # HPO may search {32, 64, 128}
  layers: 4                               # HPO tunes this

# ── Optimizer: AdamW (template default) ──
optimizer: torch.optim.AdamW
optimizer_config:
  lr: 1.e-2                               # HPO tunes this in [1e-4, 1e-1]
  weight_decay: 1.e-2

# ── Scheduler: Cosine annealing ──
scheduler: torch.optim.lr_scheduler.CosineAnnealingLR
scheduler_config:
  T_max: 50                               # MUST equal epochs (never searched)
  eta_min: 1.e-6                          # HPO tunes this

# ── Training ──
epochs: 50                                # Cosine compresses into epochs: prefer full-length HPO
batch_size: 256
seeds: [42]                               # Single seed for HPO speed (2+ for seed_aggregate: mean_std)

# ── Loss ──
criterion: torch.nn.MSELoss
criterion_config: {}

# ── Data + Validation Metrics ──
data: util.load_data                      # must return (train, val, test)
metrics: [mae, r2]                        # logged every epoch as val_mae, val_r2

# ── Early Stopping (disabled for HPO) ──
early_stopping_config:
  enabled: false
  patience: 10
  mode: min
  min_delta: 0.0001

# ── Checkpointing (disabled for HPO) ──
checkpoint_config:
  enabled: false
  save_every_n_epochs: 10
  keep_last_k: 3
  save_best: true
  monitor: val_loss
  mode: min
```

---

## Regression: opt.yaml (HPO Search)

```yaml
# ── Study ──
study_name: <MODEL>_TPE                   # e.g., FluxNet_TPE
trials: 50                                # 30-100 depending on search space
seed: 42
metric: val_loss                          # or val_r2 (needs r2 in run.yaml metrics) ...
direction: minimize                       # ... with direction: maximize
objective: final                          # final | best (use best with early stopping)
seed_aggregate: mean                      # mean | mean_std | worst (per-seed -> trial value)

# ── Sampler ──
sampler:
  name: optuna.samplers.TPESampler
  kwargs:
    multivariate: true                    # joint model of interacting params (lr x eta_min)
    group: true                           # needed with multivariate for conditional spaces
    constant_liar: true                   # parallel workers: avoid duplicate proposals
    # n_startup_trials: 10               # Uncomment to customize

# ── Pruner ──
pruner:
  name: pruner.PFLPruner
  kwargs:
    n_startup_trials: 10                  # Run first N trials without pruning
    n_warmup_epochs: 2                    # Hard minimum (template 5 for 50 epochs); rank check gates the rest
    top_k: 10                             # Prune only trials worse than all top K (same epoch, same seed)
    rank_rho_min: 0.8                     # Spearman(value at this epoch, final value) over completed trials
    # min_rank_trials: 5                  # Completed trials needed for the rank check
    # target_epoch: defaults to run.yaml epochs (set automatically)

# ── Search Space ──
# Tune: lr, eta_min, layers (and nodes)
# Fix: T_max (= epochs)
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
      min: 1.e-4                          # AdamW range; template best trials at ~1e-2
      max: 1.e-1
      log: true
  scheduler_config:
    eta_min:
      type: float
      min: 1.e-7
      max: 1.e-4
      log: true
```

---

## Regression: best.yaml (Post-HPO Final Training)

```yaml
# ── Project Identification ──
project: <PROJECT>_v<VERSION>_<MODEL>     # Remove _Opt suffix (e.g., SolarFlux_v0.3_FluxNet)
device: cuda:0

# ── Model ──
net: <module.ClassName>
net_config:
  nodes: <FROM_HPO or same as run.yaml>
  layers: <FROM_HPO>                      # Selected trial value

# ── Optimizer: AdamW ──
optimizer: torch.optim.AdamW
optimizer_config:
  lr: <FROM_HPO>                          # Selected trial value (e.g., 1.1e-2)
  weight_decay: 1.e-2

# ── Scheduler: Cosine annealing ──
scheduler: torch.optim.lr_scheduler.CosineAnnealingLR
scheduler_config:
  T_max: 50                               # == epochs
  eta_min: <FROM_HPO>                     # Selected trial value

# ── Training ──
epochs: 50                                # Full training (task-dependent); keep T_max equal
batch_size: 256
seeds: [58, 89, 231, 928, 814]           # Multi-seed for statistical significance

# ── Loss ──
criterion: torch.nn.MSELoss
criterion_config: {}

# ── Data + Validation Metrics ──
data: util.load_data                      # must return (train, val, test)
metrics: [mae, r2]

# ── Saved model (optional) ──
training_config:
  restore_best_weights: false             # true: model.pt = best epoch by `monitor` (default val_loss)

# ── Early Stopping (recommended for long training) ──
early_stopping_config:
  enabled: true
  patience: 30
  mode: min
  min_delta: 0.0001

# ── Checkpointing ──
checkpoint_config:
  enabled: true
  save_every_n_epochs: 25
  keep_last_k: 3
  save_best: true
  monitor: val_loss
  mode: min
```

---

## Classification: run.yaml (HPO Base)

```yaml
project: <PROJECT>_v<VERSION>_<MODEL>
device: cuda:0

net: <module.ClassName>                   # e.g., recipes.classification.model.SimpleCNN
net_config:
  channels: 32                            # FIXED during HPO
  num_classes: 10                         # FIXED — dataset dependent

optimizer: torch.optim.AdamW
optimizer_config:
  lr: 1.e-3
  weight_decay: 1.e-2

scheduler: torch.optim.lr_scheduler.CosineAnnealingLR
scheduler_config:
  T_max: 10                               # == epochs
  eta_min: 1.e-5

epochs: 10
batch_size: 128                           # Smaller for image data
seeds: [42]

criterion: torch.nn.CrossEntropyLoss      # Classification loss
criterion_config: {}

data: recipes.classification.data.load_data   # train/val + official FashionMNIST test set
metrics: [accuracy]                       # logged every epoch as val_accuracy

early_stopping_config:
  enabled: false
  patience: 10
  mode: min
  min_delta: 0.0001

checkpoint_config:
  enabled: false
  save_every_n_epochs: 10
  keep_last_k: 3
  save_best: true
  monitor: val_loss
  mode: min
```

---

## Classification: opt.yaml (HPO Search)

```yaml
study_name: <MODEL>_TPE
trials: 50
seed: 42
metric: val_loss
direction: minimize

sampler:
  name: optuna.samplers.TPESampler
  kwargs:
    multivariate: true
    group: true
    constant_liar: true

pruner:
  name: pruner.PFLPruner
  kwargs:
    n_startup_trials: 10
    n_warmup_epochs: 2                    # hard minimum; the rank check gates pruning
    top_k: 10
    rank_rho_min: 0.8
    # target_epoch: defaults to run.yaml epochs

search_space:
  net_config:
    channels:
      type: categorical
      choices: [16, 32, 64]
  optimizer_config:
    lr:
      type: float
      min: 1.e-4
      max: 1.e-1
      log: true
  scheduler_config:
    eta_min:
      type: float
      min: 1.e-7
      max: 1.e-4
      log: true
```

---

## Alternative: SPlus + ExpHyperbolicLR

The template default before 2026-11-29. It is still supported (`OptimizerModeCallback` switches SPlus between train and eval mode). On the template's MLP regression task it lost an equal-budget comparison to AdamW + cosine (test MSE 0.0041 / 0.0063 vs 0.0028 / 0.0028 over two replicate studies, with about 30× larger seed spread); use it when the user asks for it or when it wins on their task.

### run.yaml

```yaml
optimizer: pytorch_optimizer.SPlus
optimizer_config:
  lr: 3.e-1                              # HPO tunes this; 0.3 worked for the template MLP
  eps: 1.e-10

scheduler: pytorch_scheduler.ExpHyperbolicLRScheduler
scheduler_config:
  total_steps: 150                       # Full training scale, NOT synced to HPO epochs
  upper_bound: 400                       # Must be >= total_steps; fixed, not searched
  min_lr: 1.e-6                          # HPO tunes this

epochs: 10                               # Short HPO is fine (epoch-insensitive scheduler)
```

### opt.yaml search_space

```yaml
search_space:
  net_config:
    layers:
      type: int
      min: 2
      max: 5
  optimizer_config:
    lr:
      type: float
      min: 1.e-3                          # SPlus range: [1e-3, 1e+0] ([1e-2, 1e+0] for MLPs like the template's)
      max: 1.e+0                          # NEVER use [1e-5, 1e-2] for SPlus
      log: true
  scheduler_config:
    min_lr:
      type: float
      min: 1.e-7
      max: 1.e-3
      log: true
```

**Note**: For best.yaml, set `total_steps` to the final `epochs` and keep `upper_bound` unchanged.

---

## Field Reference

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `project` | str | Yes | Project identifier. Convention: `<NAME>_v<VER>_<MODEL>` |
| `device` | str | Yes | `cuda:0`, `cuda:1`, or `cpu` |
| `net` | str | Yes | Module.Class path for model |
| `net_config` | dict | Yes | Kwargs passed to model constructor as `hparams` |
| `optimizer` | str | Yes | Module.Class path for optimizer |
| `optimizer_config` | dict | Yes | Kwargs passed to optimizer (must include `lr`) |
| `scheduler` | str | Yes | Module.Class path for scheduler |
| `scheduler_config` | dict | Yes | Kwargs passed to scheduler |
| `epochs` | int | Yes | Number of training epochs |
| `batch_size` | int | Yes | Batch size for DataLoader |
| `seeds` | list[int] | Yes | Random seeds for reproducibility |
| `criterion` | str | Yes | Module.Class path for loss function |
| `criterion_config` | dict | Yes | Kwargs passed to loss constructor (often `{}`) |
| `data` | str | No | Module.function path of the data loader (default `util.load_data`); returns `(train, val, test)` or `(train, val)` |
| `metrics` | list[str] | No | Validation metrics logged as `val_<name>`: `mse`, `mae`, `r2`, `accuracy`, or `module.Class` (default `[]`; not part of the config hash) |
| `early_stopping_config` | dict | No | See below |
| `checkpoint_config` | dict | No | See below |
| `monitor` | str | No | Early-stopping monitor and default HPO metric: `val_loss` (default) or `val_<name>` of a configured metric; `early_stopping_config.mode` must match its direction (`max` for `val_r2`/`val_accuracy`) |
| `training_config` | dict | No | Training-loop options; `restore_best_weights: true` saves the best epoch by `monitor` as `model.pt` (default `false`; implied by HPO `objective: best`) |

### early_stopping_config

| Sub-field | Type | Default | Description |
|-----------|------|---------|-------------|
| `enabled` | bool | false | Enable early stopping |
| `patience` | int | 10 | Epochs without improvement before stopping |
| `mode` | str | "min" | "min" (lower is better) or "max" |
| `min_delta` | float | 0.0001 | Minimum improvement threshold (percent) |

### checkpoint_config

| Sub-field | Type | Default | Description |
|-----------|------|---------|-------------|
| `enabled` | bool | false | Enable checkpointing |
| `save_every_n_epochs` | int | 10 | Save checkpoint every N epochs |
| `keep_last_k` | int | 3 | Keep only last K periodic checkpoints |
| `save_best` | bool | true | Save best model separately |
| `monitor` | str | "val_loss" | Monitor for `best.pt`: `val_loss` or `val_<name>` of a configured metric |
| `mode` | str | "min" | "min" or "max" for monitor metric |
