---
title: Hyperparameter Optimization
nav_order: 4
---

# Hyperparameter Optimization

This chapter explains how to run HPO, how to design a good search space, and — most importantly — **why** the choices made here work.

---

## The HPO Philosophy

The temptation in HPO is to tune everything. Resist it.

The guiding principle here is: **fix capacity, search expressiveness.** In the default MLP architecture, `nodes` controls how wide the network is — that is its capacity to store information. `layers` controls how many nonlinear transformations it applies — that is its expressiveness. These two parameters have very different roles.

Fixing `nodes` and tuning `layers` makes HPO trials comparable to each other: every trial has the same number of parameters per layer, so differences in validation loss are due to depth (expressiveness), not raw parameter count. If you tune both simultaneously, a shallow-but-wide network and a deep-but-narrow network can reach the same loss for completely different reasons, and the optimizer cannot learn a useful signal about either dimension.

The same reasoning applies to `total_steps` and `upper_bound` in the scheduler: these define the shape of the learning rate schedule and should remain fixed relative to the training duration. Let HPO search for the right learning rate magnitude and floor (`lr`, `min_lr`) rather than the schedule geometry.

**Rule of thumb:** tune at most 3–5 parameters per HPO run. More parameters than that causes combinatorial explosion — you need exponentially more trials to cover the space.

---

## Search Space Design

The search space is defined in a separate YAML file (e.g., `configs/optimize_template.yaml`). It is grouped by config category (`net_config`, `optimizer_config`, `scheduler_config`) and each parameter has a type and bounds.

**Supported types:**

| Type | Required fields | Optional fields | Notes |
|---|---|---|---|
| `int` | `min`, `max` | `step` | Discrete integer range |
| `float` | `min`, `max` | `log: true` | Continuous; use `log` for orders-of-magnitude ranges |
| `categorical` | `choices` | — | Explicit list; use for architecture choices |

Here is a complete, well-designed search space for the template's default `SPlus` + `ExpHyperbolicLR` combination (HPO run config). For the documented alternative, AdamW + `CosineAnnealingLR`, see [Alternative: AdamW + cosine](#alternative-adamw--cosine).

```yaml
# configs/hpo.yaml
study_name: MyProject_HPO
trials: 50
seed: 42
metric: val_loss
direction: minimize

sampler:
  name: optuna.samplers.TPESampler
  kwargs:
    multivariate: true      # joint model of interacting parameters (lr x min_lr)
    group: true             # needed with multivariate for conditional spaces
    constant_liar: true     # parallel workers: avoid proposing the same point

pruner:
  name: pruner.PFLPruner
  kwargs:
    n_startup_trials: 10
    n_warmup_epochs: 2      # hard minimum; the rank check decides when pruning is reliable
    top_k: 10
    rank_rho_min: 0.8       # Spearman(value at this epoch, final value) over completed trials
    # target_epoch defaults to the run config's epochs

search_space:
  net_config:
    layers:
      type: int
      min: 3
      max: 6
  optimizer_config:
    lr:
      type: float
      min: 1.e-3
      max: 1.e+0
      log: true
  scheduler_config:
    min_lr:
      type: float
      min: 1.e-7
      max: 1.e-3
      log: true
```

**What to tune, and what not to:**

- `layers`: tune. Depth has a large effect on whether the network can capture the target function's complexity.
- `lr`: tune, with a wide log-scale range. SPlus has internal eigenvalue-based scaling (see next section), so `1e-3` to `1e+0` is the correct range — not `1e-5` to `1e-2`.
- `min_lr`: tune. The learning rate floor determines how much fine-tuning the scheduler provides at convergence.
- `nodes`: **do not tune**. Fix it based on your memory budget and desired model size.
- `upper_bound`: **do not tune**. This is a schedule geometry parameter. Set it once based on how quickly you expect the model to converge.
- `total_steps`: **do not tune**. Fix it to match the number of HPO epochs (10).

---

## SPlus + ExpHyperbolicLR: Why 10 Epochs Is Enough

This section addresses the most important practical insight in this template. SPlus + ExpHyperbolicLR is the template default (`configs/run_template.yaml`: `lr: 0.3`, `eps: 1e-10`, `total_steps: 50`, `upper_bound: 400`, `min_lr: 1e-5`; `configs/optimize_template.yaml` searches `lr` in `[1e-2, 1.0]` and `min_lr` in `[1e-7, 1e-4]`, log, with `upper_bound` fixed).

### SPlus: wide lr range is correct

SPlus (from `pytorch_optimizer`) is a second-order-inspired optimizer that applies an internal eigenvalue-based scaling to each parameter update. The effective step size is much smaller than the nominal `lr` you pass to it. A `lr=0.1` with SPlus behaves more like `lr=1e-4` with Adam in terms of actual parameter movement.

This is why the HPO range for `lr` must be `[1e-3, 1e+0]` (log scale). If you narrow it to `[1e-5, 1e-2]` — a reasonable range for Adam — you will miss the effective region entirely and HPO will return a suboptimal result. Do not change this range.

The template's regression task shows how large the effect is (SPlus + ExpHyperbolicLR MLP, 50 epochs, data noise floor 0.0025). The original `run_template.yaml` default `lr: 1e-3` trained to a validation loss of 0.74 (R² about 0). On 5 fresh seeds per candidate, `lr: 0.1` reached 0.0254 ± 0.0042 (R² 0.951), `lr: 0.3` 0.0085 ± 0.0016 (R² 0.984, test 0.0089), and `lr: 0.5` 0.0071 ± 0.0039 with one seed at 0.0137. The template uses `lr: 0.3` (lower seed variance than 0.5) and `upper_bound: 400`. In HPO, the search range `[1e-3, 1e-2]` put the best trial at its `1e-2` upper edge with only R² 0.08 (val 0.49); `[1e-3, 0.3]` reached 0.0069 with `lr` 0.27, still at the edge; `[0.03, 3]` reached 0.0045 with `lr` 0.67, inside the range. `configs/optimize_template.yaml` therefore searches `lr` in `[1e-2, 1.0]` (log). It does not search `upper_bound`: in the two wide-`lr` studies the fANOVA importances were `lr` 0.726 / `min_lr` 0.272 / `layers` 0.001 / `upper_bound` 0.001 / `nodes` 0.000 and `lr` 0.744 / `min_lr` 0.110 / `nodes` 0.104 / `layers` 0.041 / `upper_bound` 0.000, so the best trials sitting at its upper edge were noise. It stays fixed in the run config, as the next section explains.

### ExpHyperbolicLR: epoch-insensitive ordering

`ExpHyperbolicLR` (from `pytorch_scheduler`) has an unusual property: **the relative ordering of two configurations by validation loss after 10 epochs is the same as their ordering after 150 epochs**, provided the schedule shapes are comparable.

This happens because the scheduler's decay is hyperbolic — it drops quickly early and then flattens. The first 10 epochs capture the important part of the loss descent. After that, additional epochs refine the result but do not change which configuration wins.

This means you can set `epochs: 10` in the HPO run config and get reliable results that transfer to the full 150-epoch run.

**The critical detail:** set `total_steps: 10` (matching HPO epochs) in the HPO config, but `upper_bound` stays fixed. PFLPruner's `target_epoch` follows the HPO `epochs` automatically (`preflight` warns if `total_steps` != `epochs`). Here is how the two configs relate:

| Parameter | HPO run config | Best run config |
|---|---|---|
| `epochs` | 10 | 150 |
| `scheduler_config.total_steps` | 10 | 150 |
| `scheduler_config.upper_bound` | (fixed, e.g. 400) | same |
| `seeds` | `[42]` | `[58, 89, 231, 928, 814]` |

The `upper_bound` stays the same in both runs because it controls the asymptotic behavior of the schedule, not the number of steps.

---

## Alternative: AdamW + cosine

`torch.optim.AdamW` with `torch.optim.lr_scheduler.CosineAnnealingLR` is a documented alternative to the template default: `optimizer_config: {lr: 1e-2, weight_decay: 1e-2}`, `scheduler_config: {T_max: <epochs>, eta_min: 1e-6}`, and a search space of `lr` in `[1e-4, 1e-1]` and `eta_min` in `[1e-7, 1e-4]` (log), with `T_max` always equal to `epochs` and never searched.

An equal-budget comparison on the template's regression task (real GPU runs) puts numbers on it. Each arm ran 2 replicate HPO studies (sampler seeds 42 and 43) of 40 trials × 50 epochs on HPO seeds `[89, 231]`, with the template `PFLPruner`, the same `nodes`/`layers` space, and each optimizer's own `lr` range plus its final-LR parameter (`min_lr` / `eta_min`). `hpo-finalize` then re-trained the top 3 trials of every study on the same 5 fresh seeds (1001 … 5005):

| Arm | Replicate | Best HPO val | Selected trial, fresh val (5 seeds) | Test MSE (95% CI) | Test R² |
|---|---|---|---|---|---|
| SPlus + ExpHyperbolicLR | 1 | 0.00389 | 0.00385 ± 0.00066 | 0.00407 ± 0.00079 | 0.9929 |
| SPlus + ExpHyperbolicLR | 2 | 0.00446 | 0.00622 ± 0.00104 | 0.00631 ± 0.00123 | 0.9889 |
| AdamW + cosine | 1 | 0.00250 | 0.00251 ± 0.00002 | 0.00285 ± 0.00005 | 0.9950 |
| AdamW + cosine | 2 | 0.00251 | 0.00252 ± 0.00003 | 0.00281 ± 0.00003 | 0.9951 |

The data's noise floor is 0.0025 (noise σ = 0.05). On this task AdamW + cosine reached it in both replicates with about 30× smaller seed-to-seed spread; its best trials used `lr` ≈ 0.01 and 64 nodes. The comparison also shows what `hpo-finalize`'s `seed_spread` catches: in AdamW replicate 2, the second candidate (HPO value 0.00252) had one fresh seed at 0.0157 against about 0.0025 for the others.

**Why it is not the default.** Both HPO and final training ran 50 epochs, which is cosine's best case (`T_max` equals the run length), and the task is a single 1-D toy regression. The template's workflow often runs HPO shorter than the final training (e.g. 10 vs 150 epochs above). ExpHyperbolicLR's curve is decoupled from the run length through `upper_bound`, so it is designed to transfer across that change, while a cosine schedule changes shape whenever `epochs` (and therefore `T_max`) changes; that case was not measured here. Use AdamW + cosine for fixed-horizon runs (HPO at the final epoch count) and for small regression problems like this one, and compare both on your own task (one HPO study per optimizer, then `hpo-finalize` with the same `--seeds`) before switching a project.

---

## PFL Pruner

Running every HPO trial to completion is wasteful. Most bad configurations reveal themselves early. The `PFLPruner` stops a trial when it is already worse, at the same point of training, than every one of the best completed trials, and only at epochs where the current ranking is known to predict the final one.

### How it works

At epoch $e$ of seed $s$ of a running trial:

1. **Divergence**: a non-finite latest value prunes the trial immediately.
2. **Startup and warmup**: nothing is pruned until `n_startup_trials` trials have completed, or before epoch `n_warmup_epochs` of the trial. The warmup is only a hard minimum; the rank check decides when pruning becomes reliable.
3. **Rank check**: over the completed trials (at least `min_rank_trials`, default 5, that ran past epoch $e$), the Spearman rank correlation between the seed-$s$ value after epoch $e$ and the seed-$s$ final value must be at least `rank_rho_min` (default 0.8). Below that, the ranking at this epoch does not yet predict the final ranking for this problem, and no trial is pruned at this epoch. `PFLPruner.rank_reliability(seed, epoch)` returns this correlation (`NaN` with too few completed trials); `pruner.spearman` computes it with average ranks for ties.
4. **Same-epoch, same-seed comparison**: the running trial's latest value, averaged over the seeds it has reported, is compared with each top-K trial's values **at the same epochs of the same seeds**. The trial is pruned when it is worse than every top-K trial, i.e. worse than the worst of them. Nothing is extrapolated.

Comparing at the same horizon needs no model of the loss curve, and because all trials share the run config's seed list and LR schedule shape, the seed-to-seed noise and the schedule cancel. The epoch at which the current ranking predicts the final one depends strongly on the problem, which is why a fixed warmup fraction cannot fit every study and the rank check gates pruning instead. In three no-pruning HPO studies replayed offline (real GPU runs, 2 seeds each: R1 = template SPlus + ExpHyperbolicLR MLP, 40 trials × 50 epochs; R2 = AdamW + cosine MLP, 40 × 50; C = FashionMNIST CNN, 16 × 15), the Spearman correlation with the final ranking was:

| Epoch | R1 | R2 | C |
|---|---|---|---|
| 5 | 0.15 | 0.85 | 0.22 |
| 10 | 0.72 | 0.89 | 0.84 |

**Why not prune on the predicted final loss?** `util.predict_final_loss` fits $L(t) = a e^{-bt} + c$ by least squares to the raw tail of a curve and evaluates it at $t = \text{target\_epoch} - 1$. As an estimate of the final loss it is unbiased in these studies (median bias about 0 from epoch 15 on R1 and R2, where the earlier EMA + 3-anchor fit was +3% on R1 and up to +276% on R2 at epoch 10). As a pruning signal, extrapolated values still cut good trials: on R1 with `n_startup_trials: 5`, `top_k: 3`, and a 30% warmup, comparing predicted final losses pruned all 3 of the true top-3 trials (the best kept trial was 3.0% worse than the true best), while the same-epoch comparison pruned none. Across 7 pruner settings × 3 studies the same-epoch rule was never worse. The only remaining misses were in C with `n_startup_trials: 5` and `top_k: 3` (16 trials), where every rule failed; the rank check reduced that to 1 top-3 trial. The predicted final loss is therefore kept for reporting only: the `predicted_final_loss` column of `LossPredictionCallback`, and `PFLPruner.top_pairs`, the `(final loss, predicted final loss)` pairs of the top-K trials.

Only trials that **completed** (all seeds ran to the end with finite values) enter the top-K set, the rank-check pool, or count toward `n_startup_trials`. Pruned and failed trials are discarded.

**Persistence.** When a trial completes, its per-seed validation curves are stored as the trial user attribute `pruner_seed_curves`. Before each trial, `run()` rebuilds the top-K set and the rank-check pool from the study storage (`PFLPruner.sync_with_study`). So restarting a study (`load_if_exists`) keeps pruning active instead of starting a new startup phase, and several worker processes sharing the same storage use the same state.

**Intermediate values.** Every epoch of every seed is also recorded with `trial.report(val_loss, step)`, where `step = seed_index * epochs + epoch`. It is therefore visible in Optuna's storage/dashboard.

Pruning cannot recover a trial it stopped, so check `hpo-finalize` (below) rather than assuming the best trial was found.

### Configuration parameters

```yaml
pruner:
  name: pruner.PFLPruner
  kwargs:
    n_startup_trials: 10   # Run these unconditionally to build a reference
    n_warmup_epochs: 5     # Hard minimum: never prune before this epoch
    top_k: 10              # Prune only trials worse than all top-K at the same epoch/seed
    rank_rho_min: 0.8      # Rank check threshold (Spearman, current vs final value)
    # min_rank_trials: 5   # Completed trials needed for the rank check
    # target_epoch: 50     # Horizon of the reported predicted final loss. Default: the run config's `epochs`
```

- `n_warmup_epochs`: keep it small (5 in the template; 2–3 for a 10-epoch HPO). It no longer has to guess when the ranking settles.
- `rank_rho_min`: raise it to prune more conservatively, lower it to prune earlier. With fewer than `min_rank_trials` completed trials that reached the epoch, nothing is pruned.
- `top_k`: larger values make pruning more conservative, since a trial must be worse than all of them. With few trials (C above: 16), small `n_startup_trials` / `top_k` values risk cutting good trials under any rule.
- `target_epoch`: leave it unset; `run()` sets it to the run config's `epochs`, so the reported prediction refers to the actual end of training. It does not affect pruning.

### Native Optuna pruners

Any `optuna.pruners.*` class also works, for example:

```yaml
pruner:
  name: optuna.pruners.MedianPruner
  kwargs:
    n_startup_trials: 5
    n_warmup_steps: 10
```

`OptimizeConfig.create_study(project, pruner=...)` attaches a native pruner to the study, and `PrunerCallback` calls `trial.should_prune()` on it. Because steps are `seed_index * epochs + epoch`, the same step means the same seed and epoch in every trial.

### Objective

The trial value is defined by four optimize-config fields, which `OptimizeConfig.run_kwargs()` passes to `util.run`:

- `metric`: `val_loss` (default) or `val_<name>` of a metric in the run config's `metrics:` list, e.g. `val_r2` or `val_accuracy`. `run()` rejects a metric the run does not produce.
- `direction`: `minimize` or `maximize`; it must match the metric's own direction (`Metric.greater_is_better`), so `val_r2` and `val_accuracy` need `maximize`. A mismatch raises `ValueError` in `run()`.
- `objective`: `final` (default) scores each seed by the metric at its **last** trained epoch; `best` by its **best** epoch (from `metrics.csv`), and also turns on the best-epoch restore: `model.pt` of every trial seed holds that epoch (see `restore_best_weights` in Chapter 2), so the saved model matches the reported value. Use `best` when early stopping is enabled, since `final` would otherwise score the epoch at which patience ran out.
- `seed_aggregate`: how per-seed values become the trial value. `mean` (default); `mean_std`, the mean plus one sample standard deviation towards the worse side; or `worst`, the worst seed. `util.aggregate_seeds(values, mode, how)` implements it.

A diverged seed counts as the worst possible value (`inf` when minimizing, `-inf` when maximizing), and so does a seed without a recorded value. Per seed, `seed_manifest.json` stores `best_val_loss`, `final_<metric>` and `best_<metric>` (read from `metrics.csv` with `util.csv_column` and `util.final_and_best`); `SeedManifest.get_values(key)` returns them, mapping the `val_loss` keys of seeds recorded by older template versions.

**Why `mean_std` or `worst`?** With few seeds per trial, a configuration that is good on average but fragile can win the study. In the template HPO, a trial with HPO value 0.005 (rank 3, 2 seeds) gave 0.0275 ± 0.040 on 3 fresh seeds. `mean_std` penalizes such seed spread; `worst` is stricter. Both need at least 2 HPO seeds to have any effect (`mean_std` uses std 0 for a single seed). `hpo-finalize` scores its candidates with the same aggregation.

For `maximize` studies, `hpo-report` sorts trials from the highest value, and the `PFLPruner` receives the negated metric, so its "worse than every top-K trial" rule applies unchanged.

---

## Reading HPO Results with hpo-report

After the HPO run completes, a SQLite database file is created (e.g., `MyProject_Opt.db`). Use `hpo-report` to analyze it:

```bash
# Auto-detect the .db file if only one exists
python cli.py hpo-report

# Explicitly specify database and optimization config for boundary warnings
python cli.py hpo-report --db MyProject_Opt.db --opt-config configs/hpo.yaml --top-k 5
```

Example output:

```
Study: MyProject_HPO (MyProject_Opt.db)
Trials: 50 total, 28 completed, 19 pruned, 3 failed

Best Trial #17
  Value: 0.000312
  Group: MLP_n_64_l_4_SP_l_3.4210e-02_EHLRS_t_10_u_400_m_1.2345e-07[17]
  net_config_layers: 4
  optimizer_config_lr: 0.03421
  scheduler_config_min_lr: 1.23e-07

┌─────────────────────────────────────────────────────┐
│               Parameter Importance                  │
├─────────────────────────┬───────────────────────────┤
│ optimizer_config_lr     │ 0.6231 ███████████████████ │
│ net_config_layers       │ 0.2847 █████████           │
│ scheduler_config_min_lr │ 0.0922 ███                 │
└─────────────────────────┴───────────────────────────┘

Boundary Warnings:
  scheduler_config_min_lr=1.23e-07 at LOWER boundary [1e-07, 1e-03]

┌──────────────────────────────────────────────────────────────┐
│                         Top 5 Trials                         │
├────┬──────────┬──────────────┬────────┬───────────┬──────────┤
│ #  │ Value    │ seed std (n) │ layers │ lr        │ min_lr   │
├────┼──────────┼──────────────┼────────┼───────────┼──────────┤
│ 17 │ 0.000312 │ n/a          │ 4      │ 3.4210e-2 │ 1.2345e-7│
│ 23 │ 0.000389 │ n/a          │ 4      │ 2.9876e-2 │ 8.9123e-7│
│  8 │ 0.000401 │ n/a          │ 5      │ 4.1234e-2 │ 1.5678e-6│
│ 31 │ 0.000445 │ n/a          │ 3      │ 3.8765e-2 │ 2.3456e-6│
│ 12 │ 0.000512 │ n/a          │ 4      │ 5.6789e-2 │ 9.8765e-7│
└────┴──────────┴──────────────┴────────┴───────────┴──────────┘

Caveats:
  parameter importance from 28 completed trials is unstable (fANOVA needs roughly 30+); treat it as a hint
  the best value is the minimum over many noisy trials on the same seeds and validation split, so it is optimistic; run `hpo-finalize` to re-train the top trials on fresh seeds and report the test split
```

**How to read each section:**

- **Stats**: the ratio of pruned to completed trials shows pruner effectiveness. The `PFLPruner` is deliberately conservative: it prunes nothing until the rank check passes and only trials worse than all of the top-K, so a low prune rate early in a study, or on problems whose ranking settles late, is expected. A very high prune rate (over 80%) may indicate the search space is too wide.
- **Best trial**: the winning configuration on the HPO seeds. Treat it as a candidate, not a result: confirm it with `hpo-finalize`.
- **Parameter importance** (fANOVA): which parameters explain the most variance in trial outcomes. If one parameter dominates (>0.7), concentrate your next search around it. If all parameters are roughly equal, the search space is well-balanced. With fewer than 30 completed trials the ranking is unstable. Optuna's fANOVA needs scikit-learn (in `requirements.txt` and `install_requirements.sh`); earlier versions swallowed the `ImportError` and silently showed no importances.
- **Boundary warnings**: if the best value is within 5% of a search bound, the optimum may lie outside your current range. Widen the bound in that direction and re-run HPO. For `log: true` parameters the 5% margin is measured in log space (for `[1e-7, 1e-3]`, the lower margin ends near `1.6e-7`); with a linear margin, values such as `min_lr = 6.7e-6` were wrongly reported as "at the LOWER boundary" of `[1e-7, 1e-3]`. Parameters with a non-positive lower bound use the linear margin.
- **Top-K table**: compare the top trials (sorted best first in the study direction). If they cluster tightly in one parameter (e.g., all top trials have `layers=4`), that parameter is well-determined. Use it as a fixed value in future runs. The `seed std (n)` column is the sample standard deviation of the trial's per-seed objective over its `n` seeds (manifest key `<objective>_<metric>` from `runs/<db name>/<group>/seed_manifest.json`; without `--opt-config` it uses `final_val_loss`). It is `n/a` for single-seed trials, as in this `seeds: [42]` example: the HPO itself then says nothing about seed noise, which is one more reason to run `hpo-finalize`.
- **Caveats**: printed when importance is unavailable (with the error, e.g. a missing scikit-learn), when importance comes from fewer than 30 completed trials, and when the gap between the best and the runner-up is smaller than 2 standard errors of the best trial's seed mean (the two are not distinguishable). The last caveat is always shown: the best value is optimistic.

With `--json`, the same information is printed as plain JSON (`top_k` entries carry `seed_std` and `n_seeds`; caveats are in `notes`).

---

## Finalizing HPO: Fresh Seeds and the Test Split

The study's best value is the best over many trials, each evaluated on the same seeds and the same validation split. Every value contains noise, and taking the best selects for favourable noise, so the best value is optimistic and the best trial is partly the luckiest one (the winner's curse). The validation split is also no longer independent: it has driven pruning, the sampler, and the selection.

`hpo-finalize` separates selection from reporting:

```bash
python -m cli hpo-finalize configs/run.yaml configs/hpo.yaml --top-k 3 --n-seeds 5 --device cuda:0

# Explicit seeds (must not overlap the run config's seeds)
python -m cli hpo-finalize configs/run.yaml configs/hpo.yaml --seeds 101,202,303

# 5-fold cross-validation over train+val for the selection score
python -m cli hpo-finalize configs/run.yaml configs/hpo.yaml --top-k 3 --cv-folds 5
```

1. It loads the study (`<project>_Opt.db`, `study_name` from the optimize config) and takes the `top_k` COMPLETE trials with finite values, best first in the study direction.
2. Each trial's run config is rebuilt with `OptimizeConfig.params_of` + `trial_run_config` and re-trained on fresh seeds: `n_seeds` deterministic seeds derived from the optimize config's `seed` and disjoint from the HPO seeds (or `--seeds`; overlap is an error). Runs go to project `<project>_Final`, group `<group>[t<trial>]`, with the study's `objective`, `metric`, `direction` and `seed_aggregate`.
3. Each candidate's saved models are evaluated on the validation split. Its `val_score` aggregates the per-seed values of the study `metric` with the study's `seed_aggregate`.
4. The candidate with the best `val_score` is selected. **Only the selected trial is evaluated on the test split** (`selected_test`), so the test split cannot influence the choice.

```
   hpo-finalize: MyProject_HPO — val_loss (minimize, mean), fresh seeds
┌───────┬───────────┬─────────────────────┬───────────┬───────────┬───────────────────┐
│ trial │ HPO value │ val (mean ± std)    │ val score │ optimism  │ worst-seed spread │
├───────┼───────────┼─────────────────────┼───────────┼───────────┼───────────────────┤
│ 23 *  │  0.000389 │ 0.000402 ± 3.1e-05  │  0.000402 │ +1.3e-05  │              0.12 │
│ 17    │  0.000312 │ 0.000417 ± 4.4e-05  │  0.000417 │ +0.000105 │              0.19 │
│  8    │  0.000401 │ 0.000613 ± 0.00042  │  0.000613 │ +0.000212 │     1.84 UNSTABLE │
└───────┴───────────┴─────────────────────┴───────────┴───────────┴───────────────────┘
* selected on validation (seeds [...]).
Selected trial test (mean ± 95% CI): loss 0.00041 ± 4e-05
Report: runs/MyProject_Final/finalize_MyProject_HPO.json
```

- `optimism` is sign-normalized so that a positive value always means the HPO value was optimistic: `val_score − HPO value` when minimizing, `HPO value − val_score` when maximizing. A large positive value for the HPO winner means its HPO value was mostly luck; in the example the runner-up is selected instead.
- `worst-seed spread` (`seed_spread`) is `|worst − median| / |median|` over the candidate's seeds (or folds); above `util.UNSTABLE_SPREAD` (1.0; for a positive loss, the worst seed is more than twice the median) the candidate is flagged `unstable`. A diverged seed gives an infinite spread. An unstable candidate can still be selected if its score is best; consider `seed_aggregate: mean_std` or `worst` when that happens.
- **Cross-validation** (`--cv-folds K`, `K >= 2`, `finalize_study(cv_folds=K)`): instead of the fixed validation split, train+val is split into `K` folds, deterministic in the optimize config's `seed` (`util._cv_folds`; subsets of one dataset are merged into one `Subset`, so tensor data keeps the fast loader). Fold `f` trains on the other folds with fresh seed `f` and is scored on fold `f` (groups `<group>[t<trial>][cv<f>]`), so every train+val sample contributes to the selection score and `val_score` aggregates over folds. For the selected trial, its `K` fold models are evaluated on the test split. `K` fresh seeds are needed; `--n-seeds` is ignored.

If the data function returns no test split, `selected_test` is `null` and only the validation ranking is available. Re-running the command resumes: seeds already completed in `<project>_Final` are skipped. The JSON report contains `metric`, `direction`, `seed_aggregate`, `cv_folds`, the seeds, `selected_trial`, `selected_test`, and per candidate `groups`, `val.per_seed` (or `val.per_fold`), `val.summary`, `val_score`, `optimism`, `seed_spread` and `unstable`. From Python, call `util.finalize_study(base_config, opt_config, study, top_k=3, n_seeds=5, cv_folds=0)`.

{: .note }
Use the test split once. Choosing among models by test loss, or going back to HPO after looking at it, makes the test estimate optimistic in the same way.

---

## Monitoring HPO in Real-time

While HPO runs, you can watch its progress in a live terminal dashboard — the same Rust TUI used for training monitoring, now with an `--hpo` mode that reads the Optuna SQLite database directly.

```bash
# In a separate terminal, while HPO is running (or after it finishes)
python -m cli monitor --hpo
```

The command auto-detects the `.db` file. If multiple databases exist, it presents a selection menu.

### Tabs

The HPO monitor has four tabs, navigable with `←→` or `Tab`:

| Tab | What it shows |
|-----|--------------|
| **Overview** | Trial scatter plot (yellow dots) overlaid with best-so-far convergence line (green). Status bar shows completed/pruned/failed/running counts. |
| **Parameters** | Grid of scatter plots — one per search-space parameter. X-axis is parameter value, Y-axis is objective. Points colored by trial state (green=complete, yellow=pruned, red=failed). Reveals which parameter regions yield good results. |
| **Best Trial** | Training curves (loss, lr, gradient norm) of the current best trial, identical to the training monitor view. Automatically switches when a new best trial appears. |
| **Trials** | Sortable table of all trials with parameters and duration. Select a row with `↑↓` and press `Enter` to see that trial's full training curves. `Esc` returns to the table. |

### Key bindings

| Key | Action | Where |
|-----|--------|-------|
| `q` | Quit | All tabs |
| `←→` / `Tab` | Switch tabs | All tabs |
| `l` | Toggle Y-axis log scale | All tabs |
| `x` | Toggle X-axis log scale | Parameters tab |
| `+` / `=` | Zoom in on Y axis | Overview, Parameters, Best Trial |
| `-` | Zoom out on Y axis | Overview, Parameters, Best Trial |
| `↑` / `↓` | Pan Y axis | Overview, Parameters, Best Trial |
| `r` | Reset Y axis to auto range | All tabs |
| `↑` / `↓` | Select trial row | Trials table |
| `Enter` | View selected trial's training curves | Trials table |
| `Esc` | Return to table | Trials detail view |

### When to use

- **During HPO**: watch the Overview scatter to see if trials are converging. If the scatter is narrowing around a region, the sampler is learning. If it stays spread out, your search space may be too large or your budget too small.
- **After HPO**: switch to the Parameters tab to visually confirm which parameters matter. The `hpo-report` command gives you numbers (fANOVA importance); the scatter plots give you intuition about the landscape shape.
- **Debugging bad runs**: use the Trials tab to inspect individual trials. Select a pruned trial to see at which epoch the loss diverged, or a failed trial to check for NaN patterns.

---

## From HPO to best.yaml

Once HPO completes and you have analyzed the results, create `best.yaml` for the final multi-seed run from the trial selected by `hpo-finalize` (or the HPO best trial if you skipped it).

Start from your HPO run config and make the following changes. The example uses the template default SPlus + ExpHyperbolicLR; with the AdamW + cosine alternative, copy `lr`, `eta_min` (and `layers`/`nodes`) from the selected trial instead and set `scheduler_config.T_max` to the final `epochs`.

```yaml
# best.yaml — final training run after HPO
project: MyProject_Best
device: cuda:0
net: model.MLP
optimizer: pytorch_optimizer.SPlus
scheduler: pytorch_scheduler.ExpHyperbolicLRScheduler
criterion: torch.nn.MSELoss
criterion_config: {}
data: util.load_data

# 1. Increase epochs from 10 to full training duration
epochs: 150

# 2. Expand seeds for statistical robustness
seeds: [58, 89, 231, 928, 814]

batch_size: 256

net_config:
  nodes: 64            # unchanged — fixed capacity
  layers: 4            # from HPO best trial

optimizer_config:
  lr: 3.421e-2         # from HPO best trial
  eps: 1.e-10

scheduler_config:
  # 3. Set total_steps to match full epochs
  total_steps: 150
  upper_bound: 400     # unchanged — fixed geometry
  min_lr: 1.234e-7     # from HPO best trial

# 4. Enable early stopping and checkpointing for the full run
early_stopping_config:
  enabled: true
  patience: 20
  mode: min
  min_delta: 0.0001

checkpoint_config:
  enabled: true
  save_every_n_epochs: 10
  keep_last_k: 3
  save_best: true
  monitor: val_loss
  mode: min
```

Then run:

```bash
python cli.py train best.yaml
```

The five seeds will each train independently and log to W&B under the same group name. Report the held-out test loss of the group:

```bash
python -m cli evaluate --project MyProject_Best --group <group> --split test
```

It prints per-seed loss and metrics, then `mean ± std` and the 95% t-interval half-width over the seeds.

{: .note }
If the boundary warning showed that `min_lr` was at the lower edge of its search range, widen the range to `[1e-8, 1e-3]` and run HPO again before creating `best.yaml`.
