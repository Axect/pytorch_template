"""Tests for util.Trainer — smoke test and callback integration."""

import os
import sys
from unittest.mock import MagicMock

import pytest
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from config import default_run_config
from callbacks import CallbackRunner, TrainingCallback
from util import Trainer, load_data


def _build_trainer_components():
    """Helper: build a tiny model, optimizer, scheduler, criterion, and data loaders."""
    torch.manual_seed(42)
    config = default_run_config().with_overrides(
        epochs=2,
        batch_size=32,
        net_config={"nodes": 16, "layers": 2},
    )
    model = config.create_model()
    optimizer = config.create_optimizer(model)
    scheduler = config.create_scheduler(optimizer)
    criterion = config.create_criterion()

    train_ds, val_ds, _ = load_data(n=100)
    dl_train = DataLoader(train_ds, batch_size=config.batch_size, shuffle=True)
    dl_val = DataLoader(val_ds, batch_size=config.batch_size)

    return model, optimizer, scheduler, criterion, dl_train, dl_val


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------

def test_trainer_smoke():
    """Trainer completes 2 epochs with tiny model and returns a loss."""
    model, optimizer, scheduler, criterion, dl_train, dl_val = _build_trainer_components()

    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        criterion=criterion,
        device="cpu",
    )

    val_loss = trainer.train(dl_train, dl_val, epochs=2)
    assert isinstance(val_loss, float)
    assert val_loss > 0


# ---------------------------------------------------------------------------
# Callback integration
# ---------------------------------------------------------------------------

def test_trainer_with_callbacks():
    """Trainer fires callback events correctly."""
    model, optimizer, scheduler, criterion, dl_train, dl_val = _build_trainer_components()

    events_fired = []

    class RecorderCallback(TrainingCallback):
        priority = 50

        def on_train_begin(self, trainer, **kwargs):
            events_fired.append("on_train_begin")

        def on_train_epoch_begin(self, trainer, epoch, **kwargs):
            events_fired.append(f"on_train_epoch_begin:{epoch}")

        def on_val_end(self, trainer, epoch, val_loss, metrics, **kwargs):
            events_fired.append(f"on_val_end:{epoch}")

        def on_epoch_end(self, trainer, epoch, train_loss, val_loss, metrics, **kwargs):
            events_fired.append(f"on_epoch_end:{epoch}")

        def on_train_end(self, trainer, **kwargs):
            events_fired.append("on_train_end")

    callback_runner = CallbackRunner([RecorderCallback()])
    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        criterion=criterion,
        callbacks=callback_runner,
        device="cpu",
    )

    trainer.train(dl_train, dl_val, epochs=2)

    assert "on_train_begin" in events_fired
    assert "on_train_epoch_begin:0" in events_fired
    assert "on_train_epoch_begin:1" in events_fired
    assert "on_val_end:0" in events_fired
    assert "on_val_end:1" in events_fired
    assert "on_epoch_end:0" in events_fired
    assert "on_epoch_end:1" in events_fired
    assert "on_train_end" in events_fired


# ---------------------------------------------------------------------------
# Resume / start_epoch
# ---------------------------------------------------------------------------

def test_trainer_resumes_from_start_epoch():
    """Trainer.train(start_epoch=k) skips epochs [0..k-1] and only fires
    epoch events for [k..epochs-1]."""
    model, optimizer, scheduler, criterion, dl_train, dl_val = _build_trainer_components()

    seen_epochs: list[int] = []

    class EpochRecorder(TrainingCallback):
        priority = 50

        def on_epoch_end(self, trainer, epoch, train_loss, val_loss, metrics, **kwargs):
            seen_epochs.append(epoch)

    trainer = Trainer(
        model=model, optimizer=optimizer, scheduler=scheduler,
        criterion=criterion, callbacks=CallbackRunner([EpochRecorder()]),
        device="cpu",
    )
    trainer.train(dl_train, dl_val, epochs=4, start_epoch=2)
    assert seen_epochs == [2, 3]


def test_trainer_no_op_when_start_epoch_at_or_past_end():
    """If start_epoch >= epochs, training is a no-op but on_train_end still fires."""
    model, optimizer, scheduler, criterion, dl_train, dl_val = _build_trainer_components()

    seen_epochs: list[int] = []
    end_fired = []

    class Recorder(TrainingCallback):
        priority = 50

        def on_epoch_end(self, trainer, epoch, train_loss, val_loss, metrics, **kwargs):
            seen_epochs.append(epoch)

        def on_train_end(self, trainer, **kwargs):
            end_fired.append(True)

    trainer = Trainer(
        model=model, optimizer=optimizer, scheduler=scheduler,
        criterion=criterion, callbacks=CallbackRunner([Recorder()]),
        device="cpu",
    )
    trainer.train(dl_train, dl_val, epochs=2, start_epoch=2)
    assert seen_epochs == []
    assert end_fired == [True]


# ---------------------------------------------------------------------------
# run() error propagation
# ---------------------------------------------------------------------------

def _tiny_loaders():
    train_ds, val_ds, _ = load_data(n=100)
    return DataLoader(train_ds, batch_size=32), DataLoader(val_ds, batch_size=32)


def _boom(*args, **kwargs):
    raise RuntimeError("boom")


def test_run_reraises_original_error(tmp_path, monkeypatch):
    """A training error surfaces as itself, not as optuna.TrialPruned."""
    import util
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(util.Trainer, "train_epoch", _boom)
    config = default_run_config().with_overrides(wandb=False, epochs=1)
    dl_train, dl_val = _tiny_loaders()
    with pytest.raises(RuntimeError, match="boom"):
        util.run(config, dl_train, dl_val, group_name="g")


def test_hpo_runtime_error_marks_trial_failed(tmp_path, monkeypatch):
    """With catch=(RuntimeError,) a failing trial is FAIL, not PRUNED."""
    import optuna
    import util
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(util.Trainer, "train_epoch", _boom)
    config = default_run_config().with_overrides(wandb=False, epochs=1)
    dl_train, dl_val = _tiny_loaders()

    study = optuna.create_study()
    study.optimize(
        lambda t: util.run(config, dl_train, dl_val, group_name=f"g{t.number}",
                           trial=t),
        n_trials=1, catch=(RuntimeError,),
    )
    assert study.trials[0].state == optuna.trial.TrialState.FAIL


class _NaNAfter(torch.nn.Module):
    """MSE that returns NaN from the (after+1)-th call onward."""
    def __init__(self, after):
        super().__init__()
        self.after, self.calls = after, 0

    def forward(self, y_pred, y):
        self.calls += 1
        loss = torch.nn.functional.mse_loss(y_pred, y)
        return loss * float("nan") if self.calls > self.after else loss


def test_run_divergence_keeps_last_finite_weights(tmp_path, monkeypatch):
    """On divergence, latest_model.pt and model.pt hold the last finite epoch."""
    import math
    import util
    from config import RunConfig
    monkeypatch.chdir(tmp_path)
    # 80 train / 20 val samples at batch 32 -> 3 train + 1 val calls per epoch.
    # after=9 -> NaN on the 2nd train batch of epoch 2.
    monkeypatch.setattr(RunConfig, "create_criterion", lambda self: _NaNAfter(9))
    config = default_run_config().with_overrides(wandb=False, epochs=5, seeds=[1])
    dl_train, dl_val = _tiny_loaders()

    loss = util.run(config, dl_train, dl_val, group_name="g")
    assert math.isinf(loss)

    run_path = tmp_path / "runs" / config.project / "g" / "1"
    latest = torch.load(run_path / "latest_model.pt", weights_only=False)
    assert latest["epoch"] == 1
    final = torch.load(run_path / "model.pt", weights_only=True)
    for k, v in final.items():
        assert torch.isfinite(v).all()
        assert torch.equal(v, latest["model_state_dict"][k])
