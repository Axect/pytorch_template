"""Tests for pruner.py — PFLPruner bookkeeping."""

import math

import optuna
import pytest

from pruner import PFLPruner
from util import run


def _report_curve(pruner, trial_id, values, seed=0):
    pruner.register_trial(trial_id)
    for epoch, v in enumerate(values):
        pruner.report(trial_id=trial_id, seed=seed, epoch=epoch, value=v)


def test_discarded_trial_not_recorded():
    """A pruned trial must not enter top_pairs or count as completed."""
    pruner = PFLPruner(n_startup_trials=0, top_k=2)
    _report_curve(pruner, 0, [100.0, 90.0, 80.0])
    pruner.discard_trial(0)
    assert pruner.top_pairs == []
    assert pruner.completed_trials == 0
    assert 0 not in pruner._trials


def test_completed_trial_recorded():
    pruner = PFLPruner(n_startup_trials=0, top_k=2)
    _report_curve(pruner, 0, [1.0 / (i + 1) for i in range(20)])
    pruner.complete_trial(0)
    assert pruner.completed_trials == 1
    assert len(pruner.top_pairs) == 1


def test_non_finite_trial_not_recorded():
    """An inf PFL would make worst_pred = inf and disable pruning forever."""
    pruner = PFLPruner(n_startup_trials=0, top_k=2)
    _report_curve(pruner, 0, [1.0, math.inf])
    pruner.complete_trial(0)
    assert pruner.top_pairs == []


class _AlwaysPrune(PFLPruner):
    def should_prune(self):
        return True


def test_run_discards_pruned_trial(sample_config, tiny_dataset, tmp_path,
                                   monkeypatch):
    """run() routes a pruned trial to discard_trial, not complete_trial."""
    from torch.utils.data import DataLoader
    monkeypatch.chdir(tmp_path)
    ds_train, ds_val = tiny_dataset
    dl_train = DataLoader(ds_train, batch_size=32)
    dl_val = DataLoader(ds_val, batch_size=32)
    config = sample_config.with_overrides(wandb=False, epochs=2)

    pruner = _AlwaysPrune(n_startup_trials=0)
    study = optuna.create_study()
    trial = study.ask()
    with pytest.raises(optuna.TrialPruned):
        run(config, dl_train, dl_val, group_name="g", trial=trial, pruner=pruner)
    assert pruner.completed_trials == 0
    assert pruner.top_pairs == []


def test_run_discards_diverged_trial(sample_config, tiny_dataset, tmp_path,
                                     monkeypatch):
    """A trial that diverges (objective = inf) must not feed the pruner, even
    though its curve holds the finite val losses reported before divergence."""
    import torch
    from torch.utils.data import DataLoader, TensorDataset
    monkeypatch.chdir(tmp_path)
    ds_train, ds_val = tiny_dataset
    xs = torch.stack([ds_train[i][0] for i in range(len(ds_train))])
    ys = torch.stack([ds_train[i][1] for i in range(len(ds_train))])
    ys[0] = float("nan")  # first batch -> non-finite training loss
    dl_train = DataLoader(TensorDataset(xs, ys), batch_size=32)
    dl_val = DataLoader(ds_val, batch_size=32)
    config = sample_config.with_overrides(wandb=False, epochs=3, seeds=[1, 2])

    pruner = PFLPruner(n_startup_trials=100)
    study = optuna.create_study()
    trial = study.ask()
    loss = run(config, dl_train, dl_val, group_name="g", trial=trial, pruner=pruner)
    assert math.isinf(loss)
    assert pruner.completed_trials == 0
    assert pruner.top_pairs == []
    assert PFLPruner.STORAGE_ATTR not in trial.user_attrs


# ---------------------------------------------------------------------------
# B: persistence via study storage, Optuna reporting, target_epoch, objective
# ---------------------------------------------------------------------------

from torch.utils.data import DataLoader

from config import OptimizeConfig, default_run_config
from util import load_data


def _loaders():
    tr, va, _ = load_data(n=100)
    return DataLoader(tr, batch_size=32), DataLoader(va, batch_size=32)


def _cfg(**kw):
    return default_run_config().with_overrides(wandb=False, **kw)


def test_sync_with_study_rebuilds_state(tmp_path, monkeypatch):
    """A fresh pruner (restarted study / other worker) recovers top-k state."""
    monkeypatch.chdir(tmp_path)
    storage = f"sqlite:///{tmp_path}/s.db"
    dl_train, dl_val = _loaders()
    config = _cfg(epochs=12, seeds=[1, 2])

    study = optuna.create_study(study_name="s", storage=storage)
    p1 = PFLPruner(n_startup_trials=100, n_warmup_epochs=0, top_k=5)
    for _ in range(2):
        t = study.ask()
        value = run(config, dl_train, dl_val, group_name=f"g{t.number}",
                    trial=t, pruner=p1)
        study.tell(t, value)

    # New process: reload the study, new pruner instance.
    study2 = optuna.load_study(study_name="s", storage=storage)
    p2 = PFLPruner(n_startup_trials=100, n_warmup_epochs=0, top_k=5)
    p2.set_max_epochs(config.epochs)  # what run() does before syncing
    p2.sync_with_study(study2)
    assert p2.completed_trials == p1.completed_trials == 2
    for a, b in zip(p2.top_pairs, p1.top_pairs):
        assert a == pytest.approx(b)

    # run() itself syncs before training: a brand-new pruner joining the
    # study sees both completed trials when the third trial starts.
    p3 = PFLPruner(n_startup_trials=100, n_warmup_epochs=0, top_k=5)
    t = study2.ask()
    run(config, dl_train, dl_val, group_name="g3", trial=t, pruner=p3)
    assert p3.completed_trials == 3


def test_pruned_trial_not_restored_by_sync(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    study = optuna.create_study()
    t = study.ask()
    pruner = _AlwaysPrune(n_startup_trials=0)
    dl_train, dl_val = _loaders()
    with pytest.raises(optuna.TrialPruned):
        run(_cfg(epochs=2), dl_train, dl_val, group_name="g", trial=t, pruner=pruner)
    study.tell(t, state=optuna.trial.TrialState.PRUNED)
    fresh = PFLPruner()
    fresh.sync_with_study(study)
    assert fresh.completed_trials == 0 and fresh.top_pairs == []


def test_intermediate_values_reported_with_seed_offset(tmp_path, monkeypatch):
    """Every epoch of every seed lands in Optuna at step seed_idx*epochs+epoch."""
    monkeypatch.chdir(tmp_path)
    study = optuna.create_study()
    t = study.ask()
    dl_train, dl_val = _loaders()
    run(_cfg(epochs=3, seeds=[7, 8]), dl_train, dl_val, group_name="g", trial=t)
    assert sorted(study.trials[0].intermediate_values) == [0, 1, 2, 3, 4, 5]


def test_native_optuna_pruner_is_honored(tmp_path, monkeypatch):
    """optuna.pruners.* work through trial.should_prune()."""
    monkeypatch.chdir(tmp_path)

    class PruneAtStep1(optuna.pruners.BasePruner):
        def prune(self, study, trial):
            return max(trial.intermediate_values, default=-1) >= 1

    pruner = PruneAtStep1()
    study = optuna.create_study(pruner=pruner)
    t = study.ask()
    dl_train, dl_val = _loaders()
    with pytest.raises(optuna.TrialPruned):
        run(_cfg(epochs=5), dl_train, dl_val, group_name="g", trial=t, pruner=pruner)
    assert sorted(study.trials[0].intermediate_values) == [0, 1]


def test_create_study_pruner_selection(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cfg = OptimizeConfig(study_name="c", trials=1, seed=0, metric="val_loss",
                         direction="minimize",
                         sampler={"name": "optuna.samplers.RandomSampler"})
    median = optuna.pruners.MedianPruner()
    assert cfg.create_study("p1", pruner=median).pruner is median
    assert isinstance(cfg.create_study("p2", pruner=PFLPruner()).pruner,
                      optuna.pruners.NopPruner)


def test_target_epoch_defaults_to_run_epochs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    pruner = PFLPruner()
    t = optuna.create_study().ask()
    dl_train, dl_val = _loaders()
    run(_cfg(epochs=4), dl_train, dl_val, group_name="g", trial=t, pruner=pruner)
    assert pruner.effective_target_epoch == 4
    assert PFLPruner(target_epoch=99).effective_target_epoch == 99


def test_metrics_average_ignores_empty_seeds():
    pruner = PFLPruner()
    trial = __import__("pruner").Trial(trial_id=0)
    trial.seed_values = {1: [2.0], 2: []}
    loss, _ = pruner._compute_trial_metrics(trial)
    assert loss == 2.0  # previously 1.0 (divided by 2 seeds)


def test_pfl_requires_minimize():
    with pytest.raises(ValueError):
        OptimizeConfig(study_name="x", trials=1, seed=0, metric="val_loss",
                       direction="maximize", pruner={"name": "pruner.PFLPruner"})


def test_objective_best_vs_final(tmp_path, monkeypatch):
    """objective='best' returns the seed-mean of min val_loss from metrics.csv."""
    import csv
    monkeypatch.chdir(tmp_path)
    dl_train, dl_val = _loaders()
    config = _cfg(epochs=6, seeds=[1, 2])
    final = run(config, dl_train, dl_val, group_name="g")
    best = run(config, dl_train, dl_val, group_name="g", objective="best")  # seeds cached

    mins, lasts = [], []
    for seed in (1, 2):
        with open(tmp_path / "runs" / config.project / "g" / str(seed) / "metrics.csv") as f:
            vals = [float(r["val_loss"]) for r in csv.DictReader(f)]
        mins.append(min(vals)); lasts.append(vals[-1])
    assert final == pytest.approx(sum(lasts) / 2)
    assert best == pytest.approx(sum(mins) / 2)
    assert best <= final
    with pytest.raises(ValueError):
        run(config, dl_train, dl_val, group_name="g", objective="median")
