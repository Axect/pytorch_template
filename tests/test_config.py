"""Tests for config.py — RunConfig creation, validation, serialization."""

import os
import sys
import tempfile

import pytest
import yaml

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from config import RunConfig, default_run_config


# ---------------------------------------------------------------------------
# Loading / validation
# ---------------------------------------------------------------------------

def test_valid_config_loads():
    """Load configs/run_template.yaml successfully."""
    config_path = os.path.join(PROJECT_ROOT, "configs", "run_template.yaml")
    config = RunConfig.from_yaml(config_path)
    assert isinstance(config, RunConfig)
    assert config.epochs > 0


def test_invalid_epochs():
    """epochs=0 raises ValueError."""
    with pytest.raises(ValueError, match="epochs must be > 0"):
        RunConfig(
            project="test", device="cpu", seeds=[1],
            net="model.MLP", optimizer="torch.optim.Adam",
            scheduler="torch.optim.lr_scheduler.StepLR",
            epochs=0, batch_size=32,
            net_config={"nodes": 8, "layers": 1},
            optimizer_config={"lr": 1e-3},
            scheduler_config={"step_size": 10},
        )


def test_invalid_batch_size():
    """batch_size=0 raises ValueError."""
    with pytest.raises(ValueError, match="batch_size must be > 0"):
        RunConfig(
            project="test", device="cpu", seeds=[1],
            net="model.MLP", optimizer="torch.optim.Adam",
            scheduler="torch.optim.lr_scheduler.StepLR",
            epochs=10, batch_size=0,
            net_config={"nodes": 8, "layers": 1},
            optimizer_config={"lr": 1e-3},
            scheduler_config={"step_size": 10},
        )


def test_empty_seeds():
    """Empty seeds list raises ValueError."""
    with pytest.raises(ValueError, match="seeds must be non-empty"):
        RunConfig(
            project="test", device="cpu", seeds=[],
            net="model.MLP", optimizer="torch.optim.Adam",
            scheduler="torch.optim.lr_scheduler.StepLR",
            epochs=10, batch_size=32,
            net_config={"nodes": 8, "layers": 1},
            optimizer_config={"lr": 1e-3},
            scheduler_config={"step_size": 10},
        )


def test_invalid_net_format():
    """net without '.' raises ValueError."""
    with pytest.raises(ValueError, match="must be in module.Class format"):
        RunConfig(
            project="test", device="cpu", seeds=[1],
            net="MLP", optimizer="torch.optim.Adam",
            scheduler="torch.optim.lr_scheduler.StepLR",
            epochs=10, batch_size=32,
            net_config={"nodes": 8, "layers": 1},
            optimizer_config={"lr": 1e-3},
            scheduler_config={"step_size": 10},
        )


def test_frozen_config(sample_config):
    """Setting attribute after creation raises AttributeError."""
    with pytest.raises(AttributeError, match="frozen"):
        sample_config.epochs = 999


def test_with_overrides(sample_config):
    """Creates new config with changed fields, original unchanged."""
    original_epochs = sample_config.epochs
    new_config = sample_config.with_overrides(epochs=100)
    assert new_config.epochs == 100
    assert sample_config.epochs == original_epochs


def test_with_overrides_deep_merge(sample_config):
    """Nested dict fields are merged, not replaced."""
    original_lr = sample_config.optimizer_config["lr"]
    new_config = sample_config.with_overrides(
        optimizer_config={"weight_decay": 0.01}
    )
    # The new config should have both the original lr and the new weight_decay
    assert new_config.optimizer_config["lr"] == original_lr
    assert new_config.optimizer_config["weight_decay"] == 0.01
    # Original should be untouched
    assert "weight_decay" not in sample_config.optimizer_config


def test_config_yaml_roundtrip(sample_config):
    """from_yaml then to_yaml produces equivalent config."""
    with tempfile.NamedTemporaryFile(suffix=".yaml", delete=False, mode="w") as f:
        tmp_path = f.name

    try:
        sample_config.to_yaml(tmp_path)
        reloaded = RunConfig.from_yaml(tmp_path)
        assert reloaded.project == sample_config.project
        assert reloaded.epochs == sample_config.epochs
        assert reloaded.batch_size == sample_config.batch_size
        assert reloaded.seeds == sample_config.seeds
        assert reloaded.net == sample_config.net
        assert reloaded.optimizer_config == sample_config.optimizer_config
        assert reloaded.scheduler_config == sample_config.scheduler_config
    finally:
        os.unlink(tmp_path)


def test_duplicate_yaml_key():
    """YAML with duplicate keys raises yaml.YAMLError."""
    duplicate_yaml = """\
project: Test1
project: Test2
device: cpu
seeds: [1]
net: model.MLP
optimizer: torch.optim.Adam
scheduler: torch.optim.lr_scheduler.StepLR
epochs: 10
batch_size: 32
net_config:
  nodes: 8
  layers: 1
optimizer_config:
  lr: 0.001
scheduler_config:
  step_size: 10
"""
    with tempfile.NamedTemporaryFile(
        suffix=".yaml", delete=False, mode="w"
    ) as f:
        f.write(duplicate_yaml)
        tmp_path = f.name

    try:
        with pytest.raises(yaml.YAMLError, match="Duplicate key"):
            RunConfig.from_yaml(tmp_path)
    finally:
        os.unlink(tmp_path)


def test_create_criterion(sample_config):
    """create_criterion() returns a callable loss function."""
    criterion = sample_config.create_criterion()
    assert callable(criterion)


def test_default_run_config():
    """default_run_config() creates a valid RunConfig."""
    config = default_run_config()
    assert isinstance(config, RunConfig)
    assert config.project == "PyTorch_Template"
    assert config.device == "cpu"
    assert config.epochs > 0
    assert config.batch_size > 0
    assert len(config.seeds) > 0


# ---------------------------------------------------------------------------
# Previously-ignored fields: monitor / metric / seed
# ---------------------------------------------------------------------------

from config import OptimizeConfig


def _opt_config(**kw):
    base = dict(study_name="s", trials=1, seed=123, metric="val_loss",
                direction="minimize",
                sampler={"name": "optuna.samplers.TPESampler"})
    base.update(kw)
    return OptimizeConfig(**base)


@pytest.mark.parametrize("override", [
    {"monitor": "val_acc"},
    {"checkpoint_config": {"monitor": "val_acc"}},
    {"checkpoint_config": {"mode": "minimum"}},
])
def test_unsupported_monitor_rejected(sample_config, override):
    with pytest.raises(ValueError):
        sample_config.with_overrides(**override)


def test_unsupported_metric_rejected():
    """OptimizeConfig accepts val_loss / val_<metric> (checked against the run
    config in run()); anything else, or a bad direction/aggregate, fails."""
    with pytest.raises(ValueError):
        _opt_config(metric="accuracy")
    with pytest.raises(ValueError):
        _opt_config(direction="min")
    with pytest.raises(ValueError):
        _opt_config(seed_aggregate="median")


def test_optimize_seed_forwarded_to_sampler():
    """Same OptimizeConfig.seed -> identical sampled sequence."""
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def sample(cfg):
        study = optuna.create_study(sampler=cfg._create_sampler())
        return [study.ask().suggest_float("x", 0, 1) for _ in range(5)]

    assert sample(_opt_config()) == sample(_opt_config())
    assert sample(_opt_config()) != sample(_opt_config(seed=7))


def test_explicit_sampler_seed_wins_and_config_not_mutated():
    cfg = _opt_config(sampler={"name": "optuna.samplers.TPESampler",
                               "kwargs": {"seed": 5}})
    import optuna

    def sample(c):
        study = optuna.create_study(sampler=c._create_sampler())
        return [study.ask().suggest_float("x", 0, 1) for _ in range(5)]

    # sampler.kwargs.seed=5 overrides top-level seed=123
    assert sample(cfg) == sample(_opt_config(seed=5))
    assert cfg.sampler["kwargs"] == {"seed": 5}
    grid = _opt_config(
        sampler={"name": "optuna.samplers.GridSampler", "kwargs": {}},
        search_space={"net_config": {"nodes": {"type": "categorical",
                                               "choices": [1, 2]}}},
    )
    grid._create_sampler()
    assert grid.sampler["kwargs"] == {}  # search_space/seed not written back


def test_scheduler_total_steps_vs_epochs_warning(sample_config):
    cfg = sample_config.with_overrides(
        scheduler="pytorch_scheduler.ExpHyperbolicLRScheduler",
        scheduler_config={"total_steps": 100, "upper_bound": 250, "min_lr": 1e-5},
    )
    assert any("total_steps" in i for i in cfg.validate_semantics())
    ok = cfg.with_overrides(scheduler_config={"total_steps": cfg.epochs})
    assert not any("total_steps" in i for i in ok.validate_semantics())


def test_optimize_objective_validated():
    with pytest.raises(ValueError):
        _opt_config(objective="median")
    assert _opt_config(objective="best").objective == "best"


def test_resumed_study_does_not_replay_proposals(tmp_path, monkeypatch):
    """Restarting a seeded study must not re-propose the same parameters,
    while a fresh study with the same seed stays reproducible."""
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    monkeypatch.chdir(tmp_path)

    def cfg(name):
        return _opt_config(study_name=name, sampler={"name": "optuna.samplers.TPESampler"})

    def ask_n(study, n):
        out = []
        for _ in range(n):
            t = study.ask()
            x = t.suggest_float("x", 0, 1)
            study.tell(t, x)
            out.append(x)
        return out

    first = ask_n(cfg("a").create_study("p"), 3)
    again = ask_n(cfg("a").create_study("p"), 3)   # restart same study
    assert set(first).isdisjoint(again)
    fresh = ask_n(cfg("b").create_study("p"), 3)   # new study, same seed
    assert fresh == first


def test_parallel_workers_do_not_repeat_proposals(tmp_path, monkeypatch):
    """Two workers started on the same study at the same time (both see an
    empty storage) must not propose identical parameters."""
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    monkeypatch.chdir(tmp_path)
    cfg = _opt_config(study_name="par", sampler={"name": "optuna.samplers.TPESampler"})
    worker_a, worker_b = cfg.create_study("p"), cfg.create_study("p")
    proposals = []
    for _ in range(4):                       # interleaved, like two processes
        for study in (worker_a, worker_b):
            t = study.ask()
            proposals.append(t.suggest_float("x", 0, 1))
            study.tell(t, proposals[-1])
    assert len(set(proposals)) == len(proposals)
