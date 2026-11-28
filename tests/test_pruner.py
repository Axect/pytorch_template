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
