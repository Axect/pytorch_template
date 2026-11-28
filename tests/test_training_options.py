"""Tests for TrainingConfig options: clipping, accumulation, AMP, grad-norm
monitoring, weight-decay groups, compile flag, dataloaders, config hash."""

import copy
import math
from dataclasses import asdict

import pytest
import torch
from torch.utils.data import DataLoader

from callbacks import CallbackRunner, GradientMonitorCallback
from config import RunConfig, TrainingConfig, default_run_config
from provenance import compute_config_hash
from util import Trainer, build_dataloaders, load_data, run


def _data(n=100):
    torch.manual_seed(0)
    return load_data(n=n)[:2]


def _model(seed=0):
    torch.manual_seed(seed)
    return default_run_config().with_overrides(
        net_config={"nodes": 16, "layers": 2}).create_model()


def _sgd(model, lr=0.1):
    return torch.optim.SGD(model.parameters(), lr=lr)


def _const_sched(opt):
    return torch.optim.lr_scheduler.LambdaLR(opt, lambda e: 1.0)


# ---------------------------------------------------------------------------
# Default path is unchanged (bit-identical to the original loop)
# ---------------------------------------------------------------------------

def _reference_epoch(model, opt, crit, dl):
    """The original Trainer.train_epoch body (before training options)."""
    model.train()
    for x, y in dl:
        loss = crit(model(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()


def test_default_trainer_matches_original_loop():
    train_ds, _ = _data()
    dl = DataLoader(train_ds, batch_size=32, shuffle=False)
    crit = torch.nn.MSELoss()

    ref = _model(); ref_opt = torch.optim.AdamW(ref.parameters(), lr=1e-2)
    for _ in range(3):
        _reference_epoch(ref, ref_opt, crit, dl)

    m = _model(); opt = torch.optim.AdamW(m.parameters(), lr=1e-2)
    trainer = Trainer(m, opt, _const_sched(opt), crit)
    for _ in range(3):
        trainer.train_epoch(dl)

    for a, b in zip(ref.parameters(), m.parameters()):
        assert torch.equal(a, b)


# ---------------------------------------------------------------------------
# Gradient accumulation
# ---------------------------------------------------------------------------

def test_grad_accumulation_matches_large_batch():
    """accum=2 x batch 16 == batch 32, including the incomplete last group."""
    train_ds, _ = _data()  # 80 samples: 32/32/16 vs (16,16)/(16,16)/(16)
    crit = torch.nn.MSELoss()

    big = _model(); big_opt = _sgd(big)
    Trainer(big, big_opt, _const_sched(big_opt), crit).train_epoch(
        DataLoader(train_ds, batch_size=32, shuffle=False))

    acc = _model(); acc_opt = _sgd(acc)
    t = Trainer(acc, acc_opt, _const_sched(acc_opt), crit, grad_accum_steps=2)
    t.train_epoch(DataLoader(train_ds, batch_size=16, shuffle=False))

    assert len(t.step_grad_norms) == 3  # optimizer steps, not micro-batches
    for a, b in zip(big.parameters(), acc.parameters()):
        assert torch.allclose(a, b, atol=1e-6)


# ---------------------------------------------------------------------------
# Clipping + grad-norm monitoring
# ---------------------------------------------------------------------------

def test_grad_clipping_bounds_update():
    train_ds, _ = _data()
    dl = DataLoader(train_ds, batch_size=80, shuffle=False)  # one step
    m = _model(); before = [p.detach().clone() for p in m.parameters()]
    opt = _sgd(m, lr=1.0)
    t = Trainer(m, opt, _const_sched(opt), torch.nn.MSELoss(), grad_clip_norm=1e-3)
    t.train_epoch(dl)
    delta = torch.sqrt(sum(((p - b) ** 2).sum() for p, b in zip(m.parameters(), before)))
    assert delta <= 1e-3 + 1e-7          # lr * clip
    assert t.step_grad_norms[0] > 1e-3   # recorded norm is the pre-clip norm


def test_gradient_monitor_uses_trainer_norms():
    train_ds, _ = _data()
    dl = DataLoader(train_ds, batch_size=32, shuffle=False)
    m = _model(); opt = _sgd(m)
    mon = GradientMonitorCallback(warn_threshold=0.0)  # every step "exceeds"
    t = Trainer(m, opt, _const_sched(opt), torch.nn.MSELoss(),
                callbacks=CallbackRunner([mon]))
    t.train_epoch(dl)
    mon.on_epoch_end(t, 0, 0.0, 0.0, {})
    expected = max(n.item() for n in t.step_grad_norms)
    assert t._max_grad_norm == pytest.approx(expected)
    assert len(t.step_grad_norms) == 3


def test_gradient_monitor_fallback_for_custom_trainer():
    """Trainers without step_grad_norms still get a (device-side) norm."""
    from unittest.mock import MagicMock
    m = _model()
    for p in m.parameters():
        p.grad = torch.ones_like(p)
    trainer = MagicMock(spec=["model", "_max_grad_norm"])
    trainer.model = m
    mon = GradientMonitorCallback()
    mon.on_train_epoch_begin(trainer, 0)
    mon.on_train_step_end(trainer, 0, 1.0)
    mon.on_epoch_end(trainer, 0, 0.0, 0.0, {})
    n_elem = sum(p.numel() for p in m.parameters())
    assert trainer._max_grad_norm == pytest.approx(math.sqrt(n_elem), rel=1e-5)


def test_gradient_monitor_fallback_for_trainer_subclass():
    """A Trainer subclass with its own train_epoch (no _optimizer_step) must
    get real norms, not a silent 0 from the empty step_grad_norms list."""
    class OwnLoopTrainer(Trainer):
        def train_epoch(self, dl_train, epoch=None, total_epochs=None):
            self.model.train()
            self.callbacks.fire("on_train_epoch_begin", trainer=self, epoch=epoch)
            for i, (x, y) in enumerate(dl_train):
                loss = self.criterion(self.model(x), y)
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
                self.callbacks.fire("on_train_step_end", trainer=self,
                                    batch_idx=i, loss=loss.item())
            return 0.0

    train_ds, _ = _data()
    dl = DataLoader(train_ds, batch_size=32, shuffle=False)
    m = _model(); opt = _sgd(m)
    mon = GradientMonitorCallback()
    t = OwnLoopTrainer(m, opt, _const_sched(opt), torch.nn.MSELoss(),
                       callbacks=CallbackRunner([mon]))
    t.train_epoch(dl)
    mon.on_epoch_end(t, 0, 0.0, 0.0, {})
    assert len(mon._fallback_norms) == len(dl)
    assert t._max_grad_norm > 0.0


# ---------------------------------------------------------------------------
# AMP
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("amp", ["bf16", "fp16"])
def test_amp_run_end_to_end(amp, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    train_ds, val_ds = _data()
    cfg = default_run_config().with_overrides(
        wandb=False, epochs=2, seeds=[1], training_config={"amp": amp})
    dl_train, dl_val = build_dataloaders(cfg, train_ds, val_ds)
    loss = run(cfg, dl_train, dl_val, group_name="g")
    assert math.isfinite(loss)
    ckpt = torch.load(tmp_path / "runs" / cfg.project / "g" / "1" / "latest_model.pt",
                      weights_only=False)
    assert ("scaler_state_dict" in ckpt) == (amp == "fp16")


def test_fp16_scaler_state_restored_on_resume(tmp_path):
    from checkpoint import load_checkpoint, save_checkpoint
    m = _model(); opt = _sgd(m); sch = _const_sched(opt)
    scaler = torch.amp.GradScaler("cpu", init_scale=1024.0)
    x = torch.randn(4, 1)
    scaler.scale(m(x).pow(2).mean()).backward()
    scaler.step(opt)
    scaler.update(new_scale=128.0)
    path = str(tmp_path / "c.pt")
    save_checkpoint(path, m, opt, sch, epoch=0, val_loss=1.0, metrics={}, scaler=scaler)
    fresh = torch.amp.GradScaler("cpu")
    load_checkpoint(path, m, opt, sch, scaler=fresh)
    assert fresh.get_scale() == 128.0


# ---------------------------------------------------------------------------
# Optimizer param groups / compile / dataloaders
# ---------------------------------------------------------------------------

def test_exclude_bias_norm_from_weight_decay():
    cfg = default_run_config().with_overrides(
        optimizer_config={"lr": 1e-3, "weight_decay": 0.1},
        training_config={"exclude_bias_norm_from_weight_decay": True})
    model = cfg.create_model()
    opt = cfg.create_optimizer(model)
    wd = {g["weight_decay"]: sum(p.numel() for p in g["params"]) for g in opt.param_groups}
    n_bias = sum(p.numel() for p in model.parameters() if p.ndim < 2)
    assert wd[0.0] == n_bias and wd[0.1] > 0
    # default: one group, unchanged behaviour
    plain = default_run_config().with_overrides(
        optimizer_config={"lr": 1e-3, "weight_decay": 0.1})
    assert len(plain.create_optimizer(plain.create_model()).param_groups) == 1


def test_exclude_bias_norm_with_optimizer_default_weight_decay():
    """AdamW decays by default (1e-2): the flag must split groups even when
    optimizer_config does not set weight_decay."""
    cfg = default_run_config().with_overrides(
        optimizer_config={"lr": 1e-3},
        training_config={"exclude_bias_norm_from_weight_decay": True})
    model = cfg.create_model()
    opt = cfg.create_optimizer(model)
    wd = {g["weight_decay"]: sum(p.numel() for p in g["params"]) for g in opt.param_groups}
    n_bias = sum(p.numel() for p in model.parameters() if p.ndim < 2)
    assert wd[0.0] == n_bias
    assert wd[torch.optim.AdamW([torch.zeros(1)]).defaults["weight_decay"]] > 0


def test_compile_flag_calls_module_compile(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    calls = []
    monkeypatch.setattr(torch.nn.Module, "compile", lambda self, *a, **k: calls.append(1))
    train_ds, val_ds = _data()
    cfg = default_run_config().with_overrides(
        wandb=False, epochs=1, seeds=[1], training_config={"compile": True})
    run(cfg, *build_dataloaders(cfg, train_ds, val_ds), group_name="g")
    assert calls == [1]


def test_build_dataloaders_options():
    train_ds, val_ds = _data()
    cfg = default_run_config().with_overrides(batch_size=8)
    dl_train, dl_val = build_dataloaders(cfg, train_ds, val_ds)
    assert dl_train.batch_size == 8 and dl_train.num_workers == 0
    assert dl_train.pin_memory is False  # cpu + auto
    cuda_cfg = cfg.with_overrides(device="cuda:0", training_config={"num_workers": 2})
    dl_train, _ = build_dataloaders(cuda_cfg, train_ds, val_ds)
    assert dl_train.pin_memory is True and dl_train.num_workers == 2


# ---------------------------------------------------------------------------
# Config: validation, hash compatibility, group names
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("tc", [
    {"grad_clip_norm": 0}, {"grad_accum_steps": 0}, {"amp": "fp8"}, {"num_workers": -1},
])
def test_training_config_validation(tc):
    with pytest.raises(ValueError):
        default_run_config().with_overrides(training_config=tc)


def test_config_hash_backward_compatible():
    """Default training_config / metrics must not change the hash of existing
    configs (written before those fields existed)."""
    import hashlib, json
    cfg = default_run_config()
    legacy = asdict(cfg); legacy.pop("training_config"); legacy.pop("metrics")
    legacy_hash = hashlib.sha256(
        json.dumps(legacy, sort_keys=True, default=str).encode()).hexdigest()
    assert compute_config_hash(cfg) == legacy_hash
    # speed-only / logging-only / saved-weights fields don't block --resume ...
    assert compute_config_hash(cfg.with_overrides(
        training_config={"num_workers": 4, "compile": True,
                         "restore_best_weights": True},
        metrics=["mae", "r2"])) == legacy_hash
    # ... but optimization-relevant ones do
    assert compute_config_hash(cfg.with_overrides(
        training_config={"grad_clip_norm": 1.0})) != legacy_hash


def test_group_name_suffix_only_for_non_default():
    cfg = default_run_config()
    assert cfg.with_overrides(training_config={"num_workers": 4}).gen_group_name() \
        == cfg.gen_group_name()
    clipped = cfg.with_overrides(training_config={"grad_clip_norm": 1.0, "amp": "bf16"})
    assert clipped.gen_group_name().endswith("_gc_1.0000e+00_amp_bf16")


@pytest.mark.parametrize("shuffle", [True, False])
def test_fast_tensor_loader_matches_dataloader(shuffle):
    """Same batches and same global-RNG consumption as torch DataLoader."""
    from util import FastTensorLoader
    train_ds, _, _ = load_data(n=1000)  # Subset of TensorDataset
    torch.manual_seed(5)
    ref = [b for _ in range(3) for b in DataLoader(train_ds, batch_size=64, shuffle=shuffle)]
    ref_next = torch.rand(1)
    torch.manual_seed(5)
    fast = FastTensorLoader(train_ds, 64, shuffle=shuffle)
    got = [b for _ in range(3) for b in fast]
    assert len(fast) == 13 and len(got) == len(ref)
    for (xa, ya), (xb, yb) in zip(ref, got):
        assert torch.equal(xa, xb) and torch.equal(ya, yb)
    assert torch.equal(torch.rand(1), ref_next)


def test_build_dataloaders_falls_back_for_generic_datasets():
    from util import FastTensorLoader

    class ListDS(torch.utils.data.Dataset):
        def __len__(self): return 10
        def __getitem__(self, i): return torch.tensor([float(i)]), torch.tensor([0.0])

    cfg = default_run_config().with_overrides(batch_size=4)
    dl, _ = build_dataloaders(cfg, ListDS(), ListDS())
    assert isinstance(dl, DataLoader)
    train_ds, val_ds = _data()
    assert isinstance(build_dataloaders(cfg, train_ds, val_ds)[0], FastTensorLoader)
    off = cfg.with_overrides(training_config={"fast_tensor_loader": False})
    assert isinstance(build_dataloaders(off, train_ds, val_ds)[0], DataLoader)
