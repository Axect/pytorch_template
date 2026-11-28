"""Tests for checkpoint.py — CheckpointManager and SeedManifest."""

import os
import sys

import pytest
import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from checkpoint import (
    CheckpointManager, SeedManifest, find_resume_checkpoint,
    load_checkpoint, save_checkpoint,
)
from config import default_run_config


def _make_model_optimizer_scheduler():
    """Helper: create a simple model, optimizer, and scheduler."""
    torch.manual_seed(42)
    config = default_run_config()
    model = config.create_model()
    optimizer = config.create_optimizer(model)
    scheduler = config.create_scheduler(optimizer)
    return model, optimizer, scheduler


# ---------------------------------------------------------------------------
# CheckpointManager
# ---------------------------------------------------------------------------

def test_save_load_checkpoint(tmp_path):
    """Save then load checkpoint restores model state."""
    model, optimizer, scheduler = _make_model_optimizer_scheduler()
    manager = CheckpointManager(run_dir=str(tmp_path))

    # Capture original state
    original_state = {k: v.clone() for k, v in model.state_dict().items()}

    # Save
    ckpt_path = os.path.join(str(tmp_path), "test_ckpt.pt")
    manager.save_checkpoint(
        ckpt_path, model, optimizer, scheduler,
        epoch=5, val_loss=0.123, metrics={"mse": 0.123},
        config_hash="abc123",
    )

    # Modify model weights
    with torch.no_grad():
        for p in model.parameters():
            p.fill_(999.0)

    # Verify weights changed
    for key in original_state:
        assert not torch.equal(model.state_dict()[key], original_state[key])

    # Load
    model2, optimizer2, scheduler2 = _make_model_optimizer_scheduler()
    checkpoint = manager.load_checkpoint(
        ckpt_path, model2, optimizer2, scheduler2,
        device="cpu", config_hash="abc123",
    )

    # Restored state should match original
    for key in original_state:
        assert torch.equal(model2.state_dict()[key], original_state[key])
    assert checkpoint["epoch"] == 5
    assert checkpoint["val_loss"] == pytest.approx(0.123)


def test_checkpoint_config_hash_mismatch(tmp_path):
    """Mismatched config hash raises ValueError."""
    model, optimizer, scheduler = _make_model_optimizer_scheduler()
    manager = CheckpointManager(run_dir=str(tmp_path))

    ckpt_path = os.path.join(str(tmp_path), "test_ckpt.pt")
    manager.save_checkpoint(
        ckpt_path, model, optimizer, scheduler,
        epoch=1, val_loss=0.5, metrics={},
        config_hash="hash_A",
    )

    model2, optimizer2, scheduler2 = _make_model_optimizer_scheduler()
    with pytest.raises(ValueError, match="Config hash mismatch"):
        manager.load_checkpoint(
            ckpt_path, model2, optimizer2, scheduler2,
            device="cpu", config_hash="hash_B",
        )


def test_checkpoint_cleanup(tmp_path):
    """Old periodic checkpoints are removed, keeping only keep_last_k."""
    model, optimizer, scheduler = _make_model_optimizer_scheduler()
    manager = CheckpointManager(
        run_dir=str(tmp_path), save_every_n=1, keep_last_k=2,
    )

    # Save 5 periodic checkpoints
    for epoch in range(5):
        path = os.path.join(str(tmp_path), f"checkpoint_epoch_{epoch}.pt")
        manager.save_checkpoint(
            path, model, optimizer, scheduler,
            epoch=epoch, val_loss=0.5, metrics={},
        )
        manager._cleanup_old_checkpoints()

    # Only keep_last_k (2) should remain
    remaining = [f for f in os.listdir(str(tmp_path)) if f.startswith("checkpoint_epoch_")]
    assert len(remaining) == 2
    # The last two should survive
    assert "checkpoint_epoch_3.pt" in remaining
    assert "checkpoint_epoch_4.pt" in remaining


# ---------------------------------------------------------------------------
# Module-level save/load + find_resume_checkpoint
# ---------------------------------------------------------------------------

def test_module_save_load_round_trip(tmp_path):
    """Module-level save_checkpoint + load_checkpoint round-trip restores
    model weights, optimizer/scheduler state, and bumps lr after scheduler step."""
    model, optimizer, scheduler = _make_model_optimizer_scheduler()

    # Step the scheduler a few times so its state is non-default
    for _ in range(3):
        optimizer.step()
        scheduler.step()

    original_state = {k: v.clone() for k, v in model.state_dict().items()}
    original_lr = optimizer.param_groups[0]["lr"]
    original_sched_state = scheduler.state_dict()

    ckpt_path = os.path.join(str(tmp_path), "latest_model.pt")
    save_checkpoint(
        ckpt_path, model, optimizer, scheduler,
        epoch=7, val_loss=0.42, metrics={"mse": 0.42},
        early_stopping_state={"counter": 2, "best_value": 0.5, "should_stop": False},
        best_value=0.4,
        config_hash="hash_X",
    )

    # Mutate state to verify load restores it
    with torch.no_grad():
        for p in model.parameters():
            p.fill_(123.0)

    model2, optimizer2, scheduler2 = _make_model_optimizer_scheduler()
    ckpt = load_checkpoint(
        ckpt_path, model2, optimizer2, scheduler2,
        device="cpu", config_hash="hash_X",
    )

    for key in original_state:
        assert torch.equal(model2.state_dict()[key], original_state[key])
    assert ckpt["epoch"] == 7
    assert ckpt["val_loss"] == pytest.approx(0.42)
    assert ckpt["best_value"] == pytest.approx(0.4)
    assert ckpt["early_stopping_state"]["counter"] == 2
    assert "rng_states" in ckpt
    # Optimizer + scheduler state restored
    assert optimizer2.param_groups[0]["lr"] == pytest.approx(original_lr)
    assert scheduler2.state_dict()["last_epoch"] == original_sched_state["last_epoch"]


def test_find_resume_checkpoint(tmp_path):
    """find_resume_checkpoint returns the file when present, None otherwise."""
    assert find_resume_checkpoint(str(tmp_path)) is None

    target = os.path.join(str(tmp_path), "latest_model.pt")
    open(target, "wb").close()
    assert find_resume_checkpoint(str(tmp_path)) == target


# ---------------------------------------------------------------------------
# SeedManifest
# ---------------------------------------------------------------------------

def test_seed_manifest_complete(tmp_path):
    """mark_complete and is_complete work correctly."""
    manifest = SeedManifest(str(tmp_path))
    assert not manifest.is_complete(42)

    manifest.mark_complete(42, val_loss=0.05, metrics={"mse": 0.05})
    assert manifest.is_complete(42)
    assert not manifest.is_complete(99)
    assert manifest.get_complete_count() == 1


def test_seed_manifest_persistence(tmp_path):
    """Manifest persists to disk and reloads."""
    manifest = SeedManifest(str(tmp_path))
    manifest.mark_complete(42, val_loss=0.05)
    manifest.mark_complete(123, val_loss=0.03)

    # Reload from disk
    manifest2 = SeedManifest(str(tmp_path))
    assert manifest2.is_complete(42)
    assert manifest2.is_complete(123)
    assert manifest2.get_complete_count() == 2
    assert manifest2.get_total_loss() == pytest.approx(0.08)


def test_checkpoint_cleanup_numeric_order(tmp_path):
    """Cleanup sorts by epoch number, not lexicographically (9 < 19)."""
    model, optimizer, scheduler = _make_model_optimizer_scheduler()
    manager = CheckpointManager(
        run_dir=str(tmp_path), save_every_n=10, keep_last_k=3,
    )
    for epoch in range(40):
        manager.maybe_save(epoch, model, optimizer, scheduler,
                           val_loss=0.5, metrics={})
    remaining = sorted(
        f for f in os.listdir(str(tmp_path)) if f.startswith("checkpoint_epoch_")
    )
    assert remaining == [
        "checkpoint_epoch_19.pt", "checkpoint_epoch_29.pt", "checkpoint_epoch_39.pt",
    ]


def test_save_checkpoint_is_atomic(tmp_path, monkeypatch):
    """A crash during torch.save leaves the previous checkpoint intact."""
    import checkpoint
    model, optimizer, scheduler = _make_model_optimizer_scheduler()
    path = str(tmp_path / "latest_model.pt")
    save_checkpoint(path, model, optimizer, scheduler, epoch=0,
                    val_loss=0.5, metrics={})

    real_save = torch.save

    def crashing_save(obj, f, *a, **kw):
        real_save(obj, f, *a, **kw)
        f.truncate(10)  # simulate a half-written file ...
        raise KeyboardInterrupt  # ... and the process being killed

    monkeypatch.setattr(checkpoint.torch, "save", crashing_save)
    with pytest.raises(KeyboardInterrupt):
        save_checkpoint(path, model, optimizer, scheduler, epoch=1,
                        val_loss=0.4, metrics={})
    monkeypatch.undo()

    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    assert ckpt["epoch"] == 0
    assert [p for p in os.listdir(tmp_path) if p.endswith(".tmp")] == []


def test_resume_reproduces_uninterrupted_run(tmp_path, monkeypatch):
    """Crash after epoch 3's checkpoint, then run(resume=True): the LR
    schedule and val curve must match a run that never stopped. Checkpoints
    are written before scheduler.step(), so resume has to replay that step."""
    import csv
    import callbacks
    from util import build_dataloaders, load_data, run

    class _Crash(BaseException):
        pass

    monkeypatch.chdir(tmp_path)
    cfg = default_run_config().with_overrides(
        wandb=False, epochs=8, seeds=[1], scheduler_config={"T_max": 8})
    torch.manual_seed(0)
    dl_train, dl_val = build_dataloaders(cfg, *load_data(n=200)[:2])

    def history(group):
        path = tmp_path / "runs" / cfg.project / group / "1" / "metrics.csv"
        with open(path, newline="") as f:
            return [(r["epoch"], r["lr"], r["val_loss"]) for r in csv.DictReader(f)]

    run(cfg, dl_train, dl_val, group_name="straight")

    real = callbacks.LatestModelCallback.on_epoch_end

    def crash_after_epoch_3(self, trainer, epoch, *a, **kw):
        real(self, trainer, epoch, *a, **kw)
        if epoch == 3:
            raise _Crash

    monkeypatch.setattr(callbacks.LatestModelCallback, "on_epoch_end", crash_after_epoch_3)
    with pytest.raises(_Crash):
        run(cfg, dl_train, dl_val, group_name="resumed")
    monkeypatch.setattr(callbacks.LatestModelCallback, "on_epoch_end", real)
    run(cfg, dl_train, dl_val, group_name="resumed", resume=True)

    assert history("resumed") == history("straight")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_load_checkpoint_to_cuda_restores_rng(tmp_path):
    """map_location='cuda:0' moves the saved RNG tensors to the GPU; restoring
    them must still work (set_rng_state needs CPU ByteTensors)."""
    model, optimizer, scheduler = _make_model_optimizer_scheduler()
    path = str(tmp_path / "latest_model.pt")
    save_checkpoint(path, model, optimizer, scheduler, epoch=0, val_loss=0.5, metrics={})
    expected_cpu = torch.rand(3)
    expected_cuda = torch.rand(3, device="cuda")
    load_checkpoint(path, model, optimizer, scheduler, device="cuda:0")
    assert torch.equal(torch.rand(3), expected_cpu)
    assert torch.equal(torch.rand(3, device="cuda"), expected_cuda)
