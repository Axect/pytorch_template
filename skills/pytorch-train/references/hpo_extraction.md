# HPO Best Parameter Extraction

Procedure for extracting the selected hyperparameters from a completed Optuna study and creating `best.yaml`.

The study's `best_trial` is the minimum over many noisy trials evaluated on the same seeds and the same validation split, so its value is optimistic and it may only be the luckiest trial. Run `hpo-finalize` first (Step 2) and build `best.yaml` from the trial it selects.

---

## Step 1: Locate the Optuna Database

After HPO, Optuna creates a SQLite database:

```
<PROJECT>_Opt.db
```

The `_Opt` suffix is automatically appended by the CLI during HPO runs. Check for it:

```bash
ls *.db
```

---

## Step 2: Re-check the Top Trials on Fresh Seeds

```bash
python -m cli hpo-finalize configs/<DIR>/<model>_run.yaml configs/<DIR>/<model>_opt.yaml \
  --top-k 3 --n-seeds 5 --device cuda:0 --json
```

This re-trains the top-3 COMPLETE trials on 5 seeds disjoint from the HPO seeds (project `<PROJECT>_Final`), scores them on validation with the study's `metric`, `direction` and `seed_aggregate`, selects the best, and evaluates only that trial on the test split (`--cv-folds K` scores with K-fold cross-validation over train+val instead). It writes `runs/<PROJECT>_Final/finalize_<STUDY_NAME>.json` with:

- `selected_trial` — trial number to use for `best.yaml` (best `val_score`)
- `selected_test` — test results of that trial: `summary.<key>.{mean,std,ci95}` for `loss` and each metric, with per-unit results in `seeds` (fixed split, `evaluate_group` format) or `per_fold` (CV); `null` without a test split
- `metric`, `direction`, `seed_aggregate`, `cv_folds` — how candidates were scored
- `candidates[]` — per trial: `trial`, `hpo_value`, `params`, `groups`, `val` (`per_seed` or `per_fold`, `summary`), `val_score`, `optimism` (> 0 = HPO value optimistic), `seed_spread`, `unstable`. Candidates carry no test results.

It trains `top_k × n_seeds` runs of run.yaml length, so queue it with pueue for long runs. Re-running skips completed seeds. Select on val only; never pick a candidate by its test loss.

---

## Step 3: Load Study and the Selected Trial

```python
import json
import os

import optuna
import yaml

# ── Load study ──
PROJECT = "<PROJECT>_v<VERSION>_<MODEL>"
STUDY_NAME = "<MODEL>_TPE"  # Must match opt.yaml study_name
DB_PATH = f"{PROJECT}_Opt.db"
FINALIZE_REPORT = f"runs/{PROJECT}_Final/finalize_{STUDY_NAME}.json"

study = optuna.load_study(
    study_name=STUDY_NAME,
    storage=f"sqlite:///{DB_PATH}"
)

# ── Selected trial (hpo-finalize), falling back to the HPO best trial ──
if os.path.exists(FINALIZE_REPORT):
    with open(FINALIZE_REPORT) as f:
        selected = json.load(f)["selected_trial"]
    trial = next(t for t in study.trials if t.number == selected)
else:
    print("No hpo-finalize report; using study.best_trial (optimistic)")
    trial = study.best_trial
print(f"Selected trial: #{trial.number}")
print(f"HPO value: {trial.value}")
print(f"Group name: {trial.user_attrs.get('group_name', 'N/A')}")
print(f"\nParameters:")
for key, value in trial.params.items():
    print(f"  {key}: {value}")
```

---

## Step 4: Map Parameters to YAML Structure

Optuna flattens parameter names as `<category>_<param>`. Map them back:

```python
def map_params_to_yaml(params: dict) -> dict:
    """Map Optuna flat params to nested YAML structure.

    Example:
        {'net_config_layers': 4, 'optimizer_config_lr': 0.342}
        ->
        {'net_config': {'layers': 4}, 'optimizer_config': {'lr': 0.342}}
    """
    yaml_overrides = {}

    # Known categories (from OptimizeConfig.search_space keys)
    categories = ['net_config', 'optimizer_config', 'scheduler_config']

    for key, value in params.items():
        matched = False
        for category in categories:
            prefix = f"{category}_"
            if key.startswith(prefix):
                param_name = key[len(prefix):]
                if category not in yaml_overrides:
                    yaml_overrides[category] = {}
                yaml_overrides[category][param_name] = value
                matched = True
                break

        if not matched:
            print(f"Warning: Could not map parameter '{key}' to any category")

    return yaml_overrides
```

---

## Step 5: Create best.yaml

```python
import copy

# ── Load base run config ──
RUN_CONFIG_PATH = "configs/<DIR>/<model>_run.yaml"
BEST_CONFIG_PATH = "configs/<DIR>/<model>_best.yaml"
FULL_EPOCHS = 150  # Task-dependent: typically 100-500

with open(RUN_CONFIG_PATH, 'r') as f:
    base_config = yaml.safe_load(f)

# ── Apply HPO-found overrides ──
best_config = copy.deepcopy(base_config)
overrides = map_params_to_yaml(trial.params)

for category, params in overrides.items():
    if category in best_config:
        best_config[category].update(params)
    else:
        best_config[category] = params

# ── Update for full training ──
best_config['epochs'] = FULL_EPOCHS
best_config['seeds'] = [58, 89, 231, 928, 814]

# Sync the scheduler length with epochs: T_max (CosineAnnealingLR, template
# default) or total_steps (ExpHyperbolicLR). Only touch the key that exists;
# adding total_steps to a cosine config would break the scheduler constructor.
for key in ('T_max', 'total_steps'):
    if key in best_config.get('scheduler_config', {}):
        best_config['scheduler_config'][key] = FULL_EPOCHS

# Remove _Opt from project name if present
best_config['project'] = best_config['project'].replace('_Opt', '')

# Enable early stopping for long training
best_config['early_stopping_config'] = {
    'enabled': True,
    'patience': 30,
    'mode': 'min',
    'min_delta': 0.0001,
}

# Enable checkpointing
best_config['checkpoint_config'] = {
    'enabled': True,
    'save_every_n_epochs': 25,
    'keep_last_k': 3,
    'save_best': True,
    'monitor': 'val_loss',
    'mode': 'min',
}

# ── Write best.yaml ──
with open(BEST_CONFIG_PATH, 'w') as f:
    yaml.dump(best_config, f, sort_keys=False, default_flow_style=False)

print(f"Created {BEST_CONFIG_PATH}")
print(f"  epochs: {FULL_EPOCHS}")
print(f"  seeds: {best_config['seeds']}")
for category, params in overrides.items():
    for k, v in params.items():
        print(f"  {category}.{k}: {v}")
```

---

## Complete One-Shot Script

Save as `extract_best.py` and run:

```python
#!/usr/bin/env python
"""Extract the selected HPO params and create best.yaml."""

import json
import os
import optuna
import yaml
import copy
import sys

# ── Configuration (edit these) ──
PROJECT_OPT = "<PROJECT>_v<VERSION>_<MODEL>_Opt"  # DB project name
STUDY_NAME = "<MODEL>_TPE"
FINALIZE_REPORT = f"runs/{PROJECT_OPT[:-len('_Opt')]}_Final/finalize_{STUDY_NAME}.json"
RUN_CONFIG = "configs/<DIR>/<model>_run.yaml"
BEST_CONFIG = "configs/<DIR>/<model>_best.yaml"
FULL_EPOCHS = 150
SEEDS = [58, 89, 231, 928, 814]

CATEGORIES = ['net_config', 'optimizer_config', 'scheduler_config']


def map_params(params):
    result = {}
    for key, value in params.items():
        for cat in CATEGORIES:
            if key.startswith(f"{cat}_"):
                param = key[len(f"{cat}_"):]
                result.setdefault(cat, {})[param] = value
                break
    return result


def main():
    # Load study
    db_path = f"{PROJECT_OPT}.db"
    try:
        study = optuna.load_study(
            study_name=STUDY_NAME,
            storage=f"sqlite:///{db_path}"
        )
    except Exception as e:
        print(f"Error loading study: {e}")
        print(f"Available studies in {db_path}:")
        summaries = optuna.study.get_all_study_summaries(f"sqlite:///{db_path}")
        for s in summaries:
            print(f"  - {s.study_name} ({s.n_trials} trials)")
        sys.exit(1)

    if os.path.exists(FINALIZE_REPORT):
        with open(FINALIZE_REPORT) as f:
            selected = json.load(f)["selected_trial"]
        trial = next(t for t in study.trials if t.number == selected)
        print(f"Selected trial #{trial.number} (hpo-finalize): HPO value {trial.value}")
    else:
        trial = study.best_trial
        print(f"Best trial #{trial.number}: {trial.value} (no hpo-finalize report; optimistic)")

    # Load base config
    with open(RUN_CONFIG, 'r') as f:
        config = yaml.safe_load(f)

    # Apply overrides
    overrides = map_params(trial.params)
    for cat, params in overrides.items():
        if cat in config:
            config[cat].update(params)

    # Update for full training
    config['epochs'] = FULL_EPOCHS
    config['seeds'] = SEEDS
    config['project'] = config['project'].replace('_Opt', '')

    for key in ('T_max', 'total_steps'):  # cosine (default) or ExpHyperbolicLR
        if key in config.get('scheduler_config', {}):
            config['scheduler_config'][key] = FULL_EPOCHS

    config['early_stopping_config'] = {
        'enabled': True, 'patience': 30, 'mode': 'min', 'min_delta': 0.0001
    }
    config['checkpoint_config'] = {
        'enabled': True, 'save_every_n_epochs': 25, 'keep_last_k': 3,
        'save_best': True, 'monitor': 'val_loss', 'mode': 'min'
    }

    # Write
    with open(BEST_CONFIG, 'w') as f:
        yaml.dump(config, f, sort_keys=False, default_flow_style=False)

    print(f"\nCreated: {BEST_CONFIG}")
    print(f"  epochs: {FULL_EPOCHS}, seeds: {SEEDS}")
    for cat, params in overrides.items():
        for k, v in params.items():
            print(f"  {cat}.{k}: {v}")


if __name__ == "__main__":
    main()
```

---

## Edge Cases

### No Completed Trials

If all trials were pruned:
```python
completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
if not completed:
    print("No completed trials. Consider:")
    print("  - Reducing PFLPruner aggressiveness (increase n_startup_trials, top_k or rank_rho_min)")
    print("  - Checking for diverging trials (a non-finite loss always prunes)")
    print("  - Increasing HPO epochs")
    print("  - Widening search space")
```

### Multiple Studies in Same DB

List all studies:
```python
summaries = optuna.study.get_all_study_summaries(f"sqlite:///{db_path}")
for s in summaries:
    print(f"{s.study_name}: {s.n_trials} trials, best={s.best_trial.value if s.best_trial else 'N/A'}")
```

### Verifying Best Config

After creating best.yaml, validate:
```bash
python -m cli validate configs/<DIR>/<model>_best.yaml
python -m cli preview configs/<DIR>/<model>_best.yaml
```

After training it, report the held-out test loss of its group (not the HPO value):
```bash
python -m cli evaluate --project <PROJECT> --group <GROUP> --split test --json
```
