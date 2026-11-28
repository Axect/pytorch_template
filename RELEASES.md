# 2026-11-29

Metric objectives, seed-robust selection, cross-validated finalization (migration M15).

- Parallel HPO workers no longer repeat proposals: samplers that take a `seed` are wrapped in `config.TrialSeededSampler`, a fresh sampler copy per trial seeded with `seed + trial.number`. The former offset by the stored trial count gave workers started together the same seed (two processes, 12 trials: 7 distinct values; now 12). Reproducibility for a new study and no replay after a restart are kept. `OptimizeConfig._existing_trial_count` and the `seed_offset` argument are removed
- Metric objectives: every `metrics.Metric` declares `greater_is_better` (`r2`, `accuracy`: `True`; `mse`, `mae`: `False`). `MetricRegistry.monitor_mode(monitor)` returns `"min"`/`"max"` for `val_loss` or `val_<name>` of a configured metric (otherwise `ValueError` listing the available monitors); `metrics.monitor_value(monitor, val_loss, metrics)` reads its value
- `RunConfig.monitor` and `checkpoint_config.monitor` accept `val_<name>`; config loading checks that the monitor exists and that `early_stopping_config.mode` (when enabled) and `checkpoint_config.mode` match its direction. New `RunConfig.monitor_mode`. `SUPPORTED_MONITORS` is removed
- `EarlyStoppingCallback(monitor=...)` tracks the run's monitor; `CheckpointCallback` passes the checkpoint monitor's value to `CheckpointManager.maybe_save(..., monitor_value=...)` for `best.pt`; `BestWeightsCallback(monitor, mode)` stores `{epoch, monitor, value, val_loss, model_state_dict}` and discards a file written for another monitor
- HPO on any metric: `OptimizeConfig.metric` may be `val_loss` or `val_<name>` (checked against the run config in `run()`), with `direction` matching the metric (`ValueError` otherwise). `PFLPruner` now supports `maximize` (the former `ValueError` is gone): `PrunerCallback(monitor, maximize)` reports the raw value to Optuna and the negated value to template pruners; a non-finite `val_loss` is reported as `inf`
- `util.run(..., metric=None, direction=None, seed_aggregate="mean")`: `metric` defaults to `run_config.monitor`. Per seed the manifest stores `best_val_loss`, `final_<metric>` and `best_<metric>` read from `metrics.csv` (`util.csv_column`, `util.final_and_best`); diverged or missing seeds count as the worst value. `SeedManifest.get_mean` is replaced by `SeedManifest.get_values(key)` (legacy entries map `final_val_loss`/`best_val_loss` to `val_loss`). An empty manifest now gives the worst value instead of 0.0
- Seed-robust selection: `OptimizeConfig.seed_aggregate` = `mean` (default) | `mean_std` (mean plus one sample std towards the worse side) | `worst`, implemented by `util.aggregate_seeds(values, mode, how)` and used for the trial value and for `hpo-finalize` selection. Motivation: in the template HPO a trial with HPO value 0.005 (rank 3, 2 seeds) gave 0.0275 ± 0.040 on 3 fresh seeds
- `OptimizeConfig.run_kwargs()` returns `{objective, metric, direction, seed_aggregate}`; `main.py` and `cli.py` call `run(..., **opt.run_kwargs())`
- `hpo-report` sorts trials by the study direction and reads per-seed values with manifest key `<objective>_<metric>`
- `hpo-finalize` scores candidates with the study metric, direction and seed aggregation (`val_score`); `optimism` is sign-normalized (> 0 = HPO value optimistic); `seed_spread` = |worst − median| / |median| flags candidates as `unstable` above `util.UNSTABLE_SPREAD` (1.0). **Only the selected trial is evaluated on the test split** (`selected_test`), so the test split cannot influence the choice; candidates no longer carry test results
- `hpo-finalize --cv-folds K` / `finalize_study(cv_folds=K)`: K-fold cross-validation over train+val for the selection score (`util._cv_folds`, deterministic in the optimize seed; subsets of one dataset are merged so the fast loader still applies). Fold `f` trains on the other folds with fresh seed `f` and is scored on fold `f` (groups `<group>[t<n>][cv<f>]`); the selected trial's K fold models are evaluated on test. New report keys: `metric`, `direction`, `seed_aggregate`, `cv_folds`, `candidates[*].{groups, val.per_seed | val.per_fold, val.summary, val_score, optimism, seed_spread, unstable}`. Helpers `_evaluate_saved` and `_summarize_results` are shared with `evaluate_group`
- AdamW + cosine documented as an alternative to the template default SPlus + ExpHyperbolicLR (the template configs keep the 2026-11-28 SPlus values: `lr` 0.3, `upper_bound` 400 fixed, `lr` search `[1e-2, 1]`; `optimize_template.yaml` gains a `seed_aggregate: mean` line). Equal-budget comparison on the template regression task (real GPU runs; 2 replicate studies per arm with sampler seeds 42/43, 40 trials × 50 epochs, HPO seeds `[89, 231]`, the template `PFLPruner`, the same `nodes`/`layers` space, each optimizer's own `lr` range plus its final-LR parameter; `hpo-finalize` top-3 on the same 5 fresh seeds 1001…5005). Selected trial test MSE (95% CI): SPlus + ExpHyperbolicLR 0.00407 ± 0.00079 and 0.00631 ± 0.00123 (R² 0.9929 / 0.9889); AdamW + cosine 0.00285 ± 0.00005 and 0.00281 ± 0.00003 (R² 0.9950 / 0.9951). Fresh-seed validation: SPlus 0.00385 ± 0.00066 and 0.00622 ± 0.00104, AdamW 0.00251 ± 0.00002 and 0.00252 ± 0.00003, against a data noise floor of 0.0025, so on this task AdamW + cosine reached the floor with about 30× smaller seed spread. Caveat: HPO and final training both ran 50 epochs, cosine's best case (`T_max` = run length), on a single 1-D toy regression. The template workflow often runs HPO shorter than the final training; ExpHyperbolicLR's horizon-decoupled curve (`upper_bound`) is designed to transfer across that change, while cosine's schedule changes with the run length (not measured here). AdamW + cosine is therefore the recommended alternative for fixed-horizon runs and similar small regression problems, not the default. The same study shows what `seed_spread` catches: in AdamW replicate 2 the second candidate (HPO value 0.00252) had one fresh seed at 0.0157 against about 0.0025 for the others

**Behavior changes:** configs whose `early_stopping_config.mode` (when enabled) or `checkpoint_config.mode` contradicts the monitor's direction now fail to load. With the default `metric: val_loss` and `seed_aggregate: mean`, trial values are unchanged. `hpo-finalize` reports no test results for non-selected candidates, and its JSON keys changed (`val_mean` and `candidates[*].test` are replaced by `val_score` and `selected_test`). Code that called `SeedManifest.get_mean` must use `get_values`.

# 2026-11-28

Evaluation methodology upgrade (migration M14).

- Replace the final-loss fit in `util.predict_final_loss`: least-squares fit of `L(t) = a·exp(-b·t) + c` to the raw tail of the curve (last `max(10, ceil(2n/3))` epochs), `(a, c)` in closed form per `b`, `b` by a 48-point log grid in `[1/max_epochs, 2]` plus golden-section refinement, evaluated at `t = max_epochs - 1`. The old 3-anchor fit on EMA-smoothed losses used unequal anchor spacing with an equal-spacing formula and overestimated the final loss early in training (noise-free `e^{-bt} + 0.1`, `b = 0.05`, 50 epochs: +195% after 11 epochs, +61% after 20). The new fit is exact on noise-free exponential tails and, on three real HPO studies, unbiased (median bias about 0 from epoch 15; the old fit was +3% and up to +276% at epoch 10). It feeds the `predicted_final_loss` column and `PFLPruner.top_pairs` only; it no longer drives pruning
- New `PFLPruner` decision rule (class name unchanged): a non-finite value prunes; no pruning before `n_startup_trials` completed trials or before epoch `n_warmup_epochs` (default now 5, a hard minimum); a **rank check** allows pruning at epoch `e` only if, over at least `min_rank_trials` (5) completed trials, the Spearman correlation between the value at `e` and the final value of the seed being trained is at least `rank_rho_min` (0.8); then the trial's mean latest value over its reported seeds is compared with each top-k trial's values at the same epochs of the same seeds, and it is pruned when worse than every top-k trial. No extrapolation. New `PFLPruner.rank_reliability(seed, epoch)` and `pruner.spearman` (average ranks for ties); completed curves are kept for the rank check and rebuilt from `pruner_seed_curves` by `sync_with_study`; `top_pairs` is now a read-only property of `(final loss, predicted final loss)`. Evidence (offline replay of 3 no-pruning HPO studies on real GPU runs, 2 seeds each: template SPlus + ExpHyperbolicLR MLP 40 × 50 epochs, AdamW + cosine MLP 40 × 50, FashionMNIST CNN 16 × 15): with `n_startup_trials 5 / top_k 3` and a 30% warmup, pruning on the tail-fit prediction cut all 3 true top-3 trials of the template study (best kept trial 3.0% worse than the true best), the same-epoch rule none; across 7 settings × 3 studies the same-epoch rule was never worse, and the rank check reduced the remaining CNN miss (16 trials, `5 / 3`, where every rule failed) to 1 top-3 trial. The epoch at which the ranking settles varies by problem (Spearman at epoch 5: 0.15 / 0.85 / 0.22; at epoch 10: 0.72 / 0.89 / 0.84), so the rank check replaces a fixed warmup fraction
- Three-way data split: `util.load_data` and `recipes/regression/data.py` take `test_ratio=0.1` and return `(train, val, test)`; the train subset is identical to the old two-way split. `recipes/classification/data.py` returns the official FashionMNIST test set. New `RunConfig.load_splits()` accepts 2- or 3-tuples (test is `None` for 2-tuples); `preflight` prints the test size or WARNs when there is no test split
- New `evaluate` CLI command (`--split train|val|test`, default `test`, `--json`): evaluates every seed's `model.pt` of a group with the config's criterion and metrics and reports per-seed values and mean ± std with a 95% t-interval. New helpers `util.evaluate_model`, `util.summarize`, `util.evaluate_group`
- New `hpo-finalize` CLI command and `util.finalize_study`: re-trains the top-k completed HPO trials on fresh seeds (disjoint from the HPO seeds) into `<project>_Final`, selects by fresh-seed validation loss, reports test loss ± 95% CI and the HPO optimism (fresh val mean − HPO value); writes `runs/<project>_Final/finalize_<study>.json`. New `OptimizeConfig.trial_run_config` and `OptimizeConfig.params_of`
- New `training_config.restore_best_weights` (default `false`, hash-exempt) and `BestWeightsCallback` (priority 93): `model.pt` holds the lowest-`val_loss` epoch. Implied by HPO `objective: best`, so the saved model matches the reported value
- New `metrics:` run-config field (built-ins `mse`, `mae`, `r2`, new `accuracy`, or `module.Class`), computed once per epoch on the whole validation set and logged as `val_<name>` in `metrics.csv` and W&B. Excluded from the config hash. Recipes set `[accuracy]` (classification) and `[mae, r2]` (regression)
- `cli analyze` uses the config's criterion and metrics with per-sample weighting (was hard-coded MSE averaged over batches); `analyze.py` iterates through a `DataLoader`
- HPO defaults: TPE `multivariate: true`, `group: true`, `constant_liar: true`; PFL `n_warmup_epochs: 5`, `top_k: 10`, `rank_rho_min: 0.8` (`min_rank_trials: 5` commented)
- Add scikit-learn to `install_requirements.sh`, and scikit-learn with its dependencies (scipy, joblib, threadpoolctl) to `requirements.txt`: Optuna's fANOVA importance needs it. `hpo-report` used to swallow the `ImportError` and always showed no importances; it now shows a caveat with the error
- `hpo-report` top-k table shows each trial's seed standard deviation and prints caveats (unstable importance with fewer than 30 completed trials, best vs runner-up within 2 SE, optimistic best value). Boundary warnings measure the 5% margin in log space for `log: true` parameters (the linear margin flagged e.g. `min_lr` 6.7e-6 as "at the LOWER boundary" of `[1e-7, 1e-3]`)
- Template defaults from GPU studies on the template's own regression task (SPlus + ExpHyperbolicLR MLP, 50 epochs, data noise floor 0.0025): `configs/run_template.yaml` `lr` 1e-3 → 0.3 and `upper_bound` 250 → 400. The old default trained to val 0.74 (R² about 0, 2 seeds); on 5 fresh seeds per candidate lr 0.1 gave 0.0254 ± 0.0042 (R² 0.951), lr 0.3 0.0085 ± 0.0016 (R² 0.984, test 0.0089), lr 0.5 0.0071 ± 0.0039 (one seed 0.0137), and 0.3 was chosen for its lower seed variance. `configs/optimize_template.yaml` search space: `lr` `[1e-3, 1e-2]` → `[1e-2, 1.0]` (log), `layers` `[3, 5]` → `[2, 5]`, and `upper_bound` is no longer searched (fixed at 400 in the run config). With the old range the best trial pinned `lr` at the 1e-2 edge and reached only R² 0.08 (val 0.49); `[1e-3, 0.3]` gave 0.0069 at lr 0.27 (still at the edge), `[0.03, 3]` 0.0045 at lr 0.67 (inside). fANOVA importance of `upper_bound` in those two wide-`lr` studies was 0.001 and 0.000 (`lr` 0.726 and 0.744), so its best values sitting at the old 400 edge were noise
- `--json` outputs of `preflight`, `hpo-report`, `evaluate`, `hpo-finalize` are written with `typer.echo`; rich no longer strips `[N]` from group names or wraps lines inside the JSON

**Behavior changes:** with the built-in regression data the validation split shrinks from 20% to 10% (10% becomes the test split), so `val_loss` values and HPO results are not directly comparable with earlier runs; the train subset is unchanged. The template default SPlus `lr` changes from 1e-3 to 0.3 and `upper_bound` from 250 to 400, so a run of the unmodified `run_template.yaml` now actually fits the data (val about 0.0085 instead of 0.74) and gets a different group name; the template search space is wider. `predicted_final_loss` values differ, pruning decisions follow the new same-epoch rule with the rank check (no pruning until enough trials have completed and the ranking at that epoch predicts the final one), and the new sampler defaults change which trials an HPO study proposes. `hpo-report` shows parameter importances once scikit-learn is installed, and fewer boundary warnings for log-scale parameters. Existing runs keep their config hash and stay resumable.

# 2026-05-06

- Promote `LatestModelCallback` to a full training-state checkpoint (`latest_model.pt` now stores model + optimizer + scheduler + RNG + early-stopping state + best_value + config_hash)
- Add `Trainer.train(start_epoch=...)` so a run can pick up partway through the epoch loop
- Wire `--resume` flag into `cli.py train` and `main.py`; `run()` gains a `resume` parameter that loads `latest_model.pt` per seed and rehydrates optimizer/scheduler/RNG with config-hash verification
- `CheckpointManager` no longer writes a redundant `latest.pt`; `latest_model.pt` is the single resume entry point. `best.pt` and periodic `checkpoint_epoch_*.pt` remain opt-in via `checkpoint_config.enabled`

# 2026-04-08

- Add dual logging: `logging: wandb` (default) or `logging: tui` for agent-friendly terminal output
- Add CSVLoggingCallback (always active): writes `metrics.csv` every epoch with dynamic column expansion
- Add TUILoggingCallback: structured per-epoch terminal output replacing W&B
- Add LatestModelCallback (always active): saves `latest_model.pt` every epoch
- Add provenance tracking: `env_snapshot.yaml` + `run_metadata.yaml` per run
- Add Rust TUI monitor (`tools/monitor/`): real-time loss curve visualization from `metrics.csv`
- Add `doctor` CLI command: system environment health check
- Add `monitor` CLI command: launch TUI monitor with auto-detection
- Improve loss prediction: shifted exponential decay `L(t) = a·exp(-b·t) + c`
- Complete migration skill documentation (M1–M6) with detailed code-level migration steps
- Add migration enforcement: pre-push hook blocks push when source files change without migration doc updates

# 2025-04-14

- Change metric of pruner: `val_loss` -> `train_loss`

# 2024-12-16

- Add PFL (Predicted Final Loss) Pruner and its documentation
  - Add PFL Pruner to optimize hyperparameter search
  - Update default optimization template with PFL Pruner configuration
  - Add Pruner documentation in README.md under Appendix section

# 2024-09-22

- Early stop when loss becomes NaN
- Fix a bug in load_best_model

# 2024-09-20

- Add `utils.select_project`

# 2024-09-10

- Support `TPE.GridSampler`
  - Add `OptimizeConfig.grid_search_space`
  - Modify `OptimizeConfig._create_sampler`
  - **Caution**: For GridSampler, all variables in search_space should be categorical
