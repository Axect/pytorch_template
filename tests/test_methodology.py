"""Tests for the evaluation methodology: PFL extrapolation, same-seed pruning,
train/val/test splits, sample-weighted evaluation, validation metrics,
best-epoch weights, and fresh-seed HPO finalization."""

import csv
import math

import numpy as np
import optuna
import pytest
import torch
from torch.utils.data import TensorDataset

from config import OptimizeConfig, default_run_config
from pruner import PFLPruner, Trial
from util import (
    build_dataloaders, evaluate_model, finalize_study, load_data,
    predict_final_loss, run, summarize,
)


# ---------------------------------------------------------------------------
# Predicted final loss
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("b", [0.05, 0.1, 0.2])
@pytest.mark.parametrize("n", [11, 20, 30])
def test_pfl_recovers_noise_free_exponential(b, n):
    T = 50
    curve = np.exp(-b * np.arange(n)) + 0.1
    true_final = np.exp(-b * (T - 1)) + 0.1
    assert predict_final_loss(list(curve), T) == pytest.approx(true_final, rel=1e-4)


def test_pfl_ranks_slow_but_better_curve_correctly():
    """A converges fast to a higher floor, B slowly to a lower one. The former
    3-anchor fit ranked B worse at epoch 20 (0.155 vs 0.121)."""
    t = np.arange(50)
    a = 0.8 * np.exp(-0.3 * t) + 0.12
    b = 1.2 * np.exp(-0.08 * t) + 0.05
    pa, pb = predict_final_loss(list(a[:20]), 50), predict_final_loss(list(b[:20]), 50)
    assert pb < pa
    assert pb == pytest.approx(b[-1], rel=1e-3)


def test_pfl_extrapolates_overfitting_upwards():
    t = np.arange(20)
    rising = 0.5 - 0.3 * np.exp(-0.1 * t)  # val loss climbing to 0.5
    assert predict_final_loss(list(rising), 50) > rising[-1]


# ---------------------------------------------------------------------------
# Pruning rule: same-epoch, same-seed comparison + rank check
# ---------------------------------------------------------------------------

def _complete(pruner, trial_id, curves):
    pruner.register_trial(trial_id)
    for seed, values in curves.items():
        for epoch, v in enumerate(values):
            pruner.report(trial_id=trial_id, seed=seed, epoch=epoch, value=v)
    pruner.complete_trial(trial_id)


def _curve(level, n=20):
    return list(level + np.linspace(1.0, 0.0, n))


def test_pruner_compares_same_epoch_same_seed():
    """Seed 0 is 1.0 harder than seed 1. A trial on seed 0 that is slightly
    better than the best trial *at the same epoch on seed 0* survives, even
    though it is far above that trial's all-seed (or final) values."""
    pruner = PFLPruner(n_startup_trials=5, n_warmup_epochs=2, top_k=1)
    for i in range(6):  # level shifts keep the ranking fixed (rank check passes)
        _complete(pruner, i, {0: _curve(1.0 + 0.1 * i), 1: _curve(0.1 * i)})
    best_seed0 = _curve(1.0)

    better = Trial(trial_id=98)
    for v in best_seed0[:8]:
        better.add_value(0, v - 0.01)
    assert not pruner._should_prune_trial(better)

    worse = Trial(trial_id=99)
    for v in best_seed0[:8]:
        worse.add_value(0, v + 0.01)
    assert pruner._should_prune_trial(worse)


def test_pruner_waits_until_ranking_is_reliable():
    """Completed trials swap order at epoch 10 (early rank vs final rank:
    Spearman -1). Before that, even a hopeless value is not pruned."""
    pruner = PFLPruner(n_startup_trials=5, n_warmup_epochs=0, top_k=3)
    for i in range(6):
        _complete(pruner, i, {0: [float(i)] * 10 + [float(5 - i)] * 10})
    assert pruner.rank_reliability(0, 5) == pytest.approx(-1.0)
    assert pruner.rank_reliability(0, 15) == pytest.approx(1.0)

    hopeless = Trial(trial_id=99)
    for _ in range(5):
        hopeless.add_value(0, 100.0)
    assert not pruner._should_prune_trial(hopeless)
    for _ in range(10):
        hopeless.add_value(0, 100.0)
    assert pruner._should_prune_trial(hopeless)


# ---------------------------------------------------------------------------
# Splits and evaluation
# ---------------------------------------------------------------------------

def test_load_data_three_way_split_keeps_former_train_subset():
    from torch.utils.data import random_split
    tr, va, te = load_data(n=200)
    assert (len(tr), len(va), len(te)) == (160, 20, 20)
    assert not set(tr.indices) & set(va.indices) | set(tr.indices) & set(te.indices)
    old_train, _ = random_split(range(200), [160, 40],
                                generator=torch.Generator().manual_seed(42))
    assert list(tr.indices) == list(old_train.indices)


def test_load_splits_accepts_two_or_three(monkeypatch):
    import config as config_mod
    cfg = default_run_config()
    monkeypatch.setattr(config_mod.RunConfig, "load_data", lambda self: ("a", "b"))
    assert cfg.load_splits() == ("a", "b", None)
    monkeypatch.setattr(config_mod.RunConfig, "load_data", lambda self: ("a", "b", "c"))
    assert cfg.load_splits() == ("a", "b", "c")
    monkeypatch.setattr(config_mod.RunConfig, "load_data", lambda self: ("a",))
    with pytest.raises(ValueError):
        cfg.load_splits()


def test_evaluate_model_weights_batches_by_size():
    """10 samples in batches of 4 (last batch 2): per-sample mean, not the
    mean of batch means; R² from the whole split."""
    torch.manual_seed(0)
    x, y = torch.randn(10, 1), torch.randn(10, 1)
    model = torch.nn.Linear(1, 1)
    out = evaluate_model(model, TensorDataset(x, y), torch.nn.MSELoss(),
                         batch_size=4, metric_names=["mse", "r2"])
    with torch.no_grad():
        pred = model(x)
    assert out["n"] == 10
    assert out["loss"] == pytest.approx(torch.mean((pred - y) ** 2).item(), rel=1e-6)
    assert out["mse"] == pytest.approx(out["loss"], rel=1e-6)
    r2 = 1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    assert out["r2"] == pytest.approx(r2.item(), rel=1e-5)


def test_summarize_t_interval():
    s = summarize([1.0, 2.0, 3.0])
    assert s["mean"] == 2.0 and s["std"] == pytest.approx(1.0)
    assert s["ci95"] == pytest.approx(4.303 / math.sqrt(3))
    assert math.isinf(summarize([1.0, math.inf])["mean"])


# ---------------------------------------------------------------------------
# run(): validation metrics and best-epoch weights
# ---------------------------------------------------------------------------

def _small_cfg(**kw):
    over = {"wandb": False, "seeds": [1], "net_config": {"nodes": 16, "layers": 2}}
    over.update(kw)
    return default_run_config().with_overrides(**over)


def _rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def test_metrics_logged_every_epoch(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cfg = _small_cfg(epochs=3, metrics=["mse", "r2"])
    tr, va, _ = load_data(n=300)
    run(cfg, *build_dataloaders(cfg, tr, va), group_name="g")
    rows = _rows(tmp_path / "runs" / cfg.project / "g" / "1" / "metrics.csv")
    assert len(rows) == 3
    for r in rows:
        assert float(r["val_mse"]) == pytest.approx(float(r["val_loss"]), rel=1e-5)
        assert float(r["val_r2"]) <= 1.0


def test_restore_best_weights_saves_lowest_val_epoch(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cfg = _small_cfg(epochs=12, optimizer_config={"lr": 0.05},
                     training_config={"restore_best_weights": True})
    tr, va, _ = load_data(n=300)
    run(cfg, *build_dataloaders(cfg, tr, va), group_name="g")
    run_dir = tmp_path / "runs" / cfg.project / "g" / "1"
    rows = _rows(run_dir / "metrics.csv")
    best_epoch = min(range(len(rows)), key=lambda i: float(rows[i]["val_loss"]))
    best = torch.load(run_dir / "best_weights.pt", weights_only=False)
    assert best["epoch"] == best_epoch
    model = cfg.create_model()
    model.load_state_dict(torch.load(run_dir / "model.pt"))
    ev = evaluate_model(model, va, cfg.create_criterion(), batch_size=cfg.batch_size)
    assert ev["loss"] == pytest.approx(float(rows[best_epoch]["val_loss"]), rel=1e-5)


# ---------------------------------------------------------------------------
# HPO finalization on fresh seeds
# ---------------------------------------------------------------------------

def _study(base, opt, tmp_path):
    study = opt.create_study(project=f"{base.project}_Opt")
    tr, va, _ = base.load_splits()
    dl_train, dl_val = build_dataloaders(base, tr, va)

    def objective(trial):
        cfg = opt.trial_run_config(base, opt.suggest_params(trial), f"{base.project}_Opt")
        return run(cfg, dl_train, dl_val, group_name=f"g[{trial.number}]", trial=trial,
                   **opt.run_kwargs())

    study.optimize(objective, n_trials=opt.trials)
    return study


def _opt(**kw):
    over = dict(study_name="s", trials=3, seed=0, metric="val_loss", direction="minimize",
                sampler={"name": "optuna.samplers.RandomSampler"},
                search_space={"optimizer_config": {
                    "lr": {"type": "float", "min": 1e-3, "max": 1e-2, "log": True}}})
    over.update(kw)
    return OptimizeConfig(**over)


def test_finalize_study_retrains_top_trials_on_fresh_seeds(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    base = _small_cfg(epochs=2, seeds=[1, 2], metrics=["mae"])
    opt = _opt()
    study = _study(base, opt, tmp_path)
    report = finalize_study(base, opt, study, top_k=2, n_seeds=2)

    assert len(report["candidates"]) == 2
    assert not set(report["seeds"]) & {1, 2}
    best_two = sorted(t.value for t in study.trials)[:2]
    assert [c["hpo_value"] for c in report["candidates"]] == best_two
    for c in report["candidates"]:
        assert set(c["val"]["per_seed"]) == {str(s) for s in report["seeds"]}
        assert "test" not in c                      # test only for the selection
        assert math.isfinite(c["optimism"])
    assert report["selected_trial"] == min(
        report["candidates"], key=lambda c: c["val_score"])["trial"]
    assert report["selected_test"]["summary"]["loss"]["n"] == 2
    assert "mae" in report["selected_test"]["summary"]
    assert (tmp_path / report["path"]).exists()


def test_finalize_maximize_metric_with_cv(tmp_path, monkeypatch):
    """val_r2 / maximize: ranking, selection and CV folds over train+val."""
    monkeypatch.chdir(tmp_path)
    base = _small_cfg(epochs=2, seeds=[1], metrics=["r2"], monitor="val_r2")
    opt = _opt(metric="val_r2", direction="maximize")
    study = _study(base, opt, tmp_path)
    report = finalize_study(base, opt, study, top_k=2, cv_folds=3)

    best_two = sorted((t.value for t in study.trials), reverse=True)[:2]
    assert [c["hpo_value"] for c in report["candidates"]] == best_two
    for c in report["candidates"]:
        assert set(c["val"]["per_fold"]) == {"fold0", "fold1", "fold2"}
        assert len(c["groups"]) == 3
    assert report["selected_trial"] == max(
        report["candidates"], key=lambda c: c["val_score"])["trial"]
    assert set(report["selected_test"]["per_fold"]) == {"fold0", "fold1", "fold2"}


def test_cv_folds_partition_train_and_val():
    from util import _cv_folds
    tr, va, _ = load_data(n=100)
    folds = _cv_folds(tr, va, 4, seed=0)
    pool = set(tr.indices) | set(va.indices)
    held_out = [set(v.indices) for _, v in folds]
    assert set().union(*held_out) == pool and sum(map(len, held_out)) == len(pool)
    for t, v in folds:
        assert not set(t.indices) & set(v.indices)
        assert set(t.indices) | set(v.indices) == pool


@pytest.mark.parametrize("mode,how,expected", [
    ("min", "mean", 2.0), ("min", "mean_std", 3.0), ("min", "worst", 3.0),
    ("max", "mean_std", 1.0), ("max", "worst", 1.0),
])
def test_aggregate_seeds(mode, how, expected):
    from util import aggregate_seeds
    assert aggregate_seeds([1.0, 2.0, 3.0], mode, how) == pytest.approx(expected)


def test_aggregate_seeds_diverged_is_worst():
    from util import aggregate_seeds
    assert aggregate_seeds([1.0, math.inf], "min") == math.inf
    assert aggregate_seeds([0.9, math.nan], "max") == -math.inf


def test_seed_spread_flags_fragile_configs():
    from util import _seed_spread, UNSTABLE_SPREAD
    assert _seed_spread([0.005, 0.0052, 0.07], "min") > UNSTABLE_SPREAD   # one bad seed
    assert _seed_spread([0.005, 0.0052, 0.0055], "min") < UNSTABLE_SPREAD
    assert _seed_spread([0.92, 0.93, 0.40], "max") < UNSTABLE_SPREAD      # 0.53/0.92


# ---------------------------------------------------------------------------
# Metric monitors
# ---------------------------------------------------------------------------

def test_monitor_validation():
    with pytest.raises(ValueError):
        _small_cfg(monitor="val_r2")                       # r2 not in metrics
    with pytest.raises(ValueError):                        # r2 improves upwards
        _small_cfg(metrics=["r2"], monitor="val_r2",
                   early_stopping_config={"enabled": True, "mode": "min"})
    cfg = _small_cfg(metrics=["r2"], monitor="val_r2",
                     early_stopping_config={"enabled": True, "mode": "max"})
    assert cfg.monitor_mode == "max"


def test_run_maximize_metric_objective(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cfg = _small_cfg(epochs=3, seeds=[1, 2], metrics=["r2"])
    tr, va, _ = load_data(n=300)
    value = run(cfg, *build_dataloaders(cfg, tr, va), group_name="g",
                metric="val_r2", direction="maximize", objective="best")
    best = [max(float(r["val_r2"]) for r in _rows(tmp_path / "runs" / cfg.project / "g" / s
                                                    / "metrics.csv")) for s in ("1", "2")]
    assert value == pytest.approx(sum(best) / 2)
    with pytest.raises(ValueError):
        run(cfg, *build_dataloaders(cfg, tr, va), group_name="g2",
            metric="val_r2", direction="minimize")


def test_pruner_callback_negates_maximize_metric():
    from callbacks import PrunerCallback

    class _Recorder:
        def __init__(self):
            self.values = []
        def report(self, trial_id, seed, epoch, value):
            self.values.append(value)
        def should_prune(self):
            return False

    class _Trial:
        number = 0
        def report(self, value, step):
            pass

    rec = _Recorder()
    cb = PrunerCallback(rec, _Trial(), seed=1, monitor="val_r2", maximize=True)
    cb.on_val_end(None, 0, val_loss=0.3, metrics={"val_r2": 0.9})
    cb.on_val_end(None, 1, val_loss=math.inf, metrics={"val_r2": 0.95})
    assert rec.values == [-0.9, math.inf]
