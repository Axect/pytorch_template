import torch
from torch.utils.data import TensorDataset, random_split
import numpy as np
import beaupy
import wandb
import optuna
from tqdm import tqdm

from config import RunConfig
from callbacks import (
    CallbackRunner, OptimizerModeCallback, EarlyStoppingCallback,
    WandbLoggingCallback, PrunerCallback, LossPredictionCallback,
    NaNDetectionCallback, CheckpointCallback,
    GradientMonitorCallback, OverfitDetectionCallback,
    CSVLoggingCallback, TUILoggingCallback, LatestModelCallback,
    BestWeightsCallback,
)
from metrics import MetricRegistry
from checkpoint import (
    CheckpointManager, SeedManifest, find_resume_checkpoint, load_checkpoint,
    atomic_torch_save,
)
from provenance import save_provenance, compute_config_hash

import random
import os
import math
import time
import contextlib
import warnings
from math import pi


def load_data(n=10000, split_ratio=0.8, seed=42, test_ratio=0.1):
    """Synthetic regression data split into (train, val, test).

    ``split_ratio`` of the samples train, ``test_ratio`` are held out as a test
    set that is only used for the final evaluation (``cli evaluate --split
    test``, ``cli hpo-finalize``), and the rest validate (early stopping,
    checkpoints, pruning, HPO selection). The train subset is the same as the
    former two-way split with the same ``split_ratio`` and ``seed``.
    """
    # Fix random seed for reproducibility
    torch.manual_seed(seed)

    x_noise = torch.rand(n) * 0.02
    x = torch.linspace(0, 1, n) + x_noise
    x = x.clamp(0, 1) # Fix x to be in [0, 1]

    noise_level = 0.05
    y = (
        1.0 * torch.sin(4 * pi * x)
        + 0.5 * torch.sin(10 * pi * x)
        + 1.5 * (x**2)
        + torch.randn(n) * noise_level
    )

    x = x.view(-1, 1)
    y = y.view(-1, 1)

    full_dataset = TensorDataset(x, y)

    train_size = int(n * split_ratio)
    test_size = int(n * test_ratio)
    val_size = n - train_size - test_size

    generator = torch.Generator().manual_seed(seed)
    train_dataset, val_dataset, test_dataset = random_split(
        full_dataset, [train_size, val_size, test_size], generator=generator
    )

    return train_dataset, val_dataset, test_dataset


def _seed_worker(worker_id: int):
    """Seed numpy/random in DataLoader workers from torch's per-worker seed."""
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def _resolve_tensor_dataset(dataset):
    """Unwrap (nested) ``Subset``s down to a ``TensorDataset``.

    Returns ``(tensors, index_map)`` where ``index_map`` maps positions in
    ``dataset`` to rows of ``tensors`` (None = identity), or ``None`` if the
    dataset is not tensor-backed.
    """
    from torch.utils.data import Subset, TensorDataset
    index_map = None
    while isinstance(dataset, Subset):
        idx = torch.as_tensor(dataset.indices, dtype=torch.long)
        index_map = idx if index_map is None else idx[index_map]
        dataset = dataset.dataset
    if isinstance(dataset, TensorDataset):
        return dataset.tensors, index_map
    return None


class FastTensorLoader:
    """Batched-indexing replacement for ``DataLoader`` over tensor datasets.

    ``DataLoader`` fetches a ``TensorDataset``/``Subset`` one sample at a time
    in Python and re-stacks the batch; this gathers each batch with a single
    index operation. It reproduces ``DataLoader(shuffle=...)`` exactly: the
    same global-RNG draws in the same order (iterator base seed, then the
    ``RandomSampler`` seed + ``randperm``), hence identical batches, and
    results identical to the plain ``DataLoader``.
    """

    num_workers = 0

    def __init__(self, dataset, batch_size: int, shuffle: bool = False,
                 pin_memory: bool = False):
        resolved = _resolve_tensor_dataset(dataset)
        if resolved is None:
            raise TypeError("FastTensorLoader needs a TensorDataset (or Subset of one)")
        tensors, index_map = resolved
        if index_map is not None:
            # Materialize the subset once; contiguous rows index faster.
            tensors = tuple(t[index_map] for t in tensors)
        if pin_memory:
            tensors = tuple(t.pin_memory() for t in tensors)
        self.dataset = dataset
        self.tensors = tensors
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.pin_memory = pin_memory
        self._n = len(dataset)

    def __len__(self):
        return math.ceil(self._n / self.batch_size)

    def __iter__(self):
        # DataLoader's iterator draws a base seed from the global RNG ...
        torch.empty((), dtype=torch.int64).random_()
        if self.shuffle:
            # ... then RandomSampler draws its own seed and permutes.
            seed = int(torch.empty((), dtype=torch.int64).random_().item())
            generator = torch.Generator()
            generator.manual_seed(seed)
            order = torch.randperm(self._n, generator=generator)
        else:
            order = None
        for start in range(0, self._n, self.batch_size):
            if order is None:
                yield tuple(t[start:start + self.batch_size] for t in self.tensors)
            else:
                idx = order[start:start + self.batch_size]
                yield tuple(t[idx] for t in self.tensors)


def build_dataloaders(run_config: RunConfig, ds_train, ds_val):
    """DataLoaders for ``run()`` using ``run_config.training_config``.

    Tensor-backed datasets use :class:`FastTensorLoader` (same batches,
    no per-sample Python) unless ``fast_tensor_loader`` is off or workers are
    requested. ``pin_memory=None`` means: pin when training on CUDA. Worker
    processes are seeded from torch's RNG, which ``set_seed`` controls.
    """
    tc = run_config.training_config
    pin = tc.pin_memory
    if pin is None:
        pin = run_config.device.startswith("cuda")
    if (tc.fast_tensor_loader and tc.num_workers == 0
            and _resolve_tensor_dataset(ds_train) is not None
            and _resolve_tensor_dataset(ds_val) is not None):
        return (
            FastTensorLoader(ds_train, run_config.batch_size, shuffle=True, pin_memory=pin),
            FastTensorLoader(ds_val, run_config.batch_size, shuffle=False, pin_memory=pin),
        )
    common = dict(
        batch_size=run_config.batch_size,
        num_workers=tc.num_workers,
        pin_memory=pin,
        persistent_workers=tc.num_workers > 0,
        worker_init_fn=_seed_worker if tc.num_workers > 0 else None,
    )
    dl_train = torch.utils.data.DataLoader(ds_train, shuffle=True, **common)
    dl_val = torch.utils.data.DataLoader(ds_val, shuffle=False, **common)
    return dl_train, dl_val


def set_seed(seed: int):
    # random
    random.seed(seed)
    # numpy
    np.random.seed(seed)
    # pytorch
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False



_PFL_MIN_POINTS = 10


def _exp_fit(b: float, s: np.ndarray, y: np.ndarray):
    """Least-squares ``y ≈ a * exp(-b * s) + c`` for a fixed rate ``b``.

    For fixed ``b`` the model is linear in ``(a, c)``, so they have a closed
    form. Returns ``(sse, a, c)``; ``sse = inf`` when the basis is degenerate.
    """
    e = np.exp(-b * s)
    e_mean, y_mean = e.mean(), y.mean()
    de = e - e_mean
    var = float(de @ de)
    if not np.isfinite(var) or var <= 0.0:
        return np.inf, 0.0, y_mean
    a = float(de @ (y - y_mean)) / var
    c = y_mean - a * e_mean
    r = y - (a * e + c)
    return float(r @ r), a, c


def predict_final_loss(losses, max_epochs):
    """Predict the loss at the last epoch of a ``max_epochs``-long run.

    Fits ``L(t) = a * exp(-b * t) + c`` by least squares to the tail of the
    raw curve (the last ``max(10, ceil(2n/3))`` epochs; ``t`` is the 0-based
    epoch index) and evaluates it at ``t = max_epochs - 1``. For each rate
    ``b`` the fit is linear in ``(a, c)``; ``b`` is found by a log-spaced grid
    search refined with golden-section search. The early transient is
    excluded because it rarely follows the same exponential as the tail, and
    ``b >= 1 / max_epochs`` (time constant at most one run length) keeps a
    noisy, nearly linear tail from being extrapolated over the whole horizon.

    Works for decreasing and increasing (overfitting) curves and for negative
    losses. A noise-free exponential tail with ``b >= 1 / max_epochs`` is
    recovered exactly. Returns the last value for fewer than 10 points or
    non-finite inputs.
    """
    y_all = np.asarray(losses, dtype=np.float64)
    n = len(y_all)
    if n < _PFL_MIN_POINTS or not np.all(np.isfinite(y_all)):
        return float(y_all[-1])

    w = min(n, max(_PFL_MIN_POINTS, -(-2 * n // 3)))
    t0 = n - w
    y = y_all[t0:]
    s = np.arange(w, dtype=np.float64)          # t - t0
    s_final = float(max(max_epochs - 1, n - 1) - t0)

    b_min = 1.0 / max(max_epochs, n)
    b_max = 2.0                                 # half-epoch time constant
    grid = np.geomspace(b_min, b_max, 48)
    sse = np.array([_exp_fit(b, s, y)[0] for b in grid])
    if not np.any(np.isfinite(sse)):
        return float(y[-1])
    k = int(np.nanargmin(sse))

    # Golden-section refinement of log(b) between the neighbouring grid points.
    lo = np.log(grid[max(k - 1, 0)])
    hi = np.log(grid[min(k + 1, len(grid) - 1)])
    g = (np.sqrt(5.0) - 1.0) / 2.0
    x1, x2 = hi - g * (hi - lo), lo + g * (hi - lo)
    f1, f2 = _exp_fit(np.exp(x1), s, y)[0], _exp_fit(np.exp(x2), s, y)[0]
    for _ in range(40):
        if f1 <= f2:
            hi, x2, f2 = x2, x1, f1
            x1 = hi - g * (hi - lo)
            f1 = _exp_fit(np.exp(x1), s, y)[0]
        else:
            lo, x1, f1 = x1, x2, f2
            x2 = lo + g * (hi - lo)
            f2 = _exp_fit(np.exp(x2), s, y)[0]
    candidates = [(sse[k], grid[k]), (f1, np.exp(x1)), (f2, np.exp(x2))]
    _, b = min(candidates, key=lambda p: p[0])

    _, a, c = _exp_fit(b, s, y)
    predicted = a * np.exp(-b * s_final) + c
    return float(predicted) if np.isfinite(predicted) else float(y[-1])


_AMP_DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16}


def make_grad_scaler(amp: str, device: str):
    """GradScaler for fp16 autocast, else None (bf16/fp32 need no scaling)."""
    if amp != "fp16":
        return None
    return torch.amp.GradScaler(torch.device(device).type)


class Trainer:
    """Epoch-based training loop.

    Optional features (all off by default, reproducing the plain loop):
      * ``grad_clip_norm`` — clip the total gradient L2 norm before each step.
      * ``grad_accum_steps`` — accumulate gradients over k micro-batches; the
        loss is divided by the true size of each group, so an incomplete last
        group is weighted correctly.
      * ``amp`` — ``"bf16"`` / ``"fp16"`` autocast for forward + loss; fp16
        uses ``scaler`` (a ``torch.amp.GradScaler``), whose state is part of
        every checkpoint.

    The total gradient norm (after unscaling, before clipping) of each
    optimizer step is kept on device in ``step_grad_norms`` for
    ``GradientMonitorCallback`` — no per-parameter host syncs.
    """

    def __init__(
        self,
        model,
        optimizer,
        scheduler,
        criterion,
        callbacks=None,
        device="cpu",
        grad_clip_norm: float | None = None,
        grad_accum_steps: int = 1,
        amp: str = "none",
        scaler=None,
        metrics=None,
    ):
        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.criterion = criterion
        self.device = device
        self.callbacks = callbacks if callbacks is not None else CallbackRunner()
        self.grad_clip_norm = grad_clip_norm
        self.grad_accum_steps = max(1, int(grad_accum_steps))
        if amp not in ("none", "bf16", "fp16"):
            raise ValueError(f"amp must be 'none', 'bf16' or 'fp16', got '{amp}'")
        self.amp = amp
        self.scaler = scaler if scaler is not None else make_grad_scaler(amp, device)
        self.step_grad_norms: list[torch.Tensor] = []
        self._total_epochs = 0
        self._loss_prediction = None
        self._max_grad_norm: float | None = None
        self._overfit_gap_ratio: float | None = None
        # Optional metrics.MetricRegistry evaluated on the whole validation set.
        self.metrics = metrics
        self.last_val_metrics: dict[str, float] = {}

    def step(self, x):
        return self.model(x)

    def _autocast(self):
        if self.amp == "none":
            return contextlib.nullcontext()
        return torch.autocast(
            device_type=torch.device(self.device).type, dtype=_AMP_DTYPES[self.amp]
        )

    def _grads(self):
        return [p.grad for p in self.model.parameters() if p.grad is not None]

    def _optimizer_step(self):
        if self.scaler is not None:
            self.scaler.unscale_(self.optimizer)
        grads = self._grads()
        if grads:
            if self.grad_clip_norm is not None:
                norm = torch.nn.utils.clip_grad_norm_(
                    [p for p in self.model.parameters() if p.grad is not None],
                    self.grad_clip_norm, foreach=True,
                )
            else:
                norm = torch.nn.utils.get_total_norm(grads, foreach=True)
            # Overflowed fp16 steps (skipped by the scaler) report 0.
            self.step_grad_norms.append(
                torch.where(torch.isfinite(norm), norm, torch.zeros_like(norm)).detach()
            )
        if self.scaler is not None:
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)

    def train_epoch(self, dl_train, epoch=None, total_epochs=None):
        self.model.train()
        self.callbacks.fire("on_train_epoch_begin", trainer=self, epoch=epoch)
        self.step_grad_norms = []
        train_loss = 0
        total_size = 0
        accum = self.grad_accum_steps
        try:
            n_batches = len(dl_train)
        except TypeError:
            n_batches = None  # iterable dataset: last partial group flushed below
        non_blocking = torch.device(self.device).type == "cuda"

        # Create progress bar description
        desc = f"Epoch {epoch+1}/{total_epochs}" if epoch is not None and total_epochs is not None else "Training"

        self.optimizer.zero_grad(set_to_none=True)
        pending = 0  # micro-batches accumulated since the last optimizer step
        for batch_idx, (x, y) in enumerate(tqdm(dl_train, desc=desc, leave=False)):
            x = x.to(self.device, non_blocking=non_blocking)
            y = y.to(self.device, non_blocking=non_blocking)
            with self._autocast():
                y_pred = self.step(x)
                loss = self.criterion(y_pred, y)
            loss_val = loss.item()
            if not math.isfinite(loss_val):
                # Stop before backward/step so a NaN/Inf gradient never
                # corrupts the weights; NaNDetectionCallback ends training.
                tqdm.write(
                    f"Non-finite training loss ({loss_val}) at batch {batch_idx}; "
                    "skipping update and ending epoch"
                )
                self.optimizer.zero_grad(set_to_none=True)
                return loss_val
            train_loss += loss_val * x.shape[0]
            total_size += x.shape[0]

            # Size of the accumulation group this batch belongs to.
            group_start = (batch_idx // accum) * accum
            group_size = accum if n_batches is None else min(accum, n_batches - group_start)
            scaled = loss / group_size if group_size > 1 else loss
            if self.scaler is not None:
                self.scaler.scale(scaled).backward()
            else:
                scaled.backward()
            pending += 1
            if pending == group_size:
                self._optimizer_step()
                pending = 0
            self.callbacks.fire("on_train_step_end", trainer=self, batch_idx=batch_idx, loss=loss_val)
        if pending:
            self._optimizer_step()  # leftover micro-batches (unsized loaders)
        train_loss /= total_size
        return train_loss

    def val_epoch(self, dl_val, epoch=None):
        self.model.eval()
        self.callbacks.fire("on_val_begin", trainer=self, epoch=epoch)
        # Accumulate on device (float64, same arithmetic as the previous
        # Python-float sum) and sync once at the end instead of per batch.
        val_loss = torch.zeros((), dtype=torch.float64, device=self.device)
        total_size = 0
        non_blocking = torch.device(self.device).type == "cuda"
        collect = self.metrics is not None and bool(self.metrics.metrics)
        preds, targets = [], []
        with torch.inference_mode():
            for x, y in tqdm(dl_val, desc="Validation", leave=False):
                x = x.to(self.device, non_blocking=non_blocking)
                y = y.to(self.device, non_blocking=non_blocking)
                with self._autocast():
                    y_pred = self.step(x)
                    loss = self.criterion(y_pred, y)
                val_loss += loss.detach().double() * x.shape[0]
                total_size += x.shape[0]
                if collect:
                    preds.append(y_pred.detach().float())
                    targets.append(y)
        val_loss = val_loss.item() / total_size
        # Logged as val_<name> next to val_loss (metrics.csv, W&B).
        self.last_val_metrics = (
            {f"val_{k}": v for k, v in
             self.metrics.compute(torch.cat(preds), torch.cat(targets)).items()}
            if collect else {}
        )
        self.callbacks.fire("on_val_end", trainer=self, epoch=epoch, val_loss=val_loss,
                            metrics=dict(self.last_val_metrics))
        return val_loss

    def train(self, dl_train, dl_val, epochs, start_epoch: int = 0):
        self._total_epochs = epochs
        self.callbacks.fire(
            "on_train_begin", trainer=self, epochs=epochs, start_epoch=start_epoch,
        )
        val_loss = 0

        if start_epoch >= epochs:
            tqdm.write(
                f"start_epoch={start_epoch} >= epochs={epochs}; nothing to do."
            )
            self.callbacks.fire("on_train_end", trainer=self)
            return val_loss

        for epoch in tqdm(range(start_epoch, epochs), desc="Overall Progress"):
            train_loss = self.train_epoch(dl_train, epoch=epoch, total_epochs=epochs)
            val_loss = self.val_epoch(dl_val, epoch=epoch)

            self.callbacks.fire(
                "on_epoch_end", trainer=self, epoch=epoch,
                train_loss=train_loss, val_loss=val_loss, metrics=dict(self.last_val_metrics),
            )

            # Check callback signals
            break_flag = False
            for cb in self.callbacks.callbacks:
                if isinstance(cb, NaNDetectionCallback) and cb.nan_detected:
                    val_loss = math.inf
                    break_flag = True
                    break
                if isinstance(cb, EarlyStoppingCallback) and cb.should_stop:
                    tqdm.write(f"Early stopping triggered at epoch {epoch}")
                    break_flag = True
                    break
            if break_flag:
                break

            self.scheduler.step()

        self.callbacks.fire("on_train_end", trainer=self)
        return val_loss


def evaluate_model(model, dataset, criterion, device="cpu", batch_size=256,
                   metric_names=None) -> dict:
    """Evaluate ``model`` on a whole dataset.

    Returns ``{"loss": ..., "n": ..., <metric>: ...}``. ``loss`` is the
    criterion averaged per sample (batch means weighted by batch size, so a
    smaller last batch is not over-weighted) and matches ``val_epoch``;
    metrics are computed once on the concatenated predictions.
    """
    from torch.utils.data import DataLoader
    from metrics import MetricRegistry
    registry = MetricRegistry(metric_names or [])
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    model.eval()
    total = torch.zeros((), dtype=torch.float64, device=device)
    n = 0
    preds, targets = [], []
    with torch.inference_mode():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            y_pred = model(x)
            total += criterion(y_pred, y).detach().double() * x.shape[0]
            n += x.shape[0]
            if registry.metrics:
                preds.append(y_pred.float())
                targets.append(y)
    if n == 0:
        raise ValueError("evaluate_model: empty dataset")
    out = {"loss": total.item() / n, "n": n}
    if registry.metrics:
        out.update(registry.compute(torch.cat(preds), torch.cat(targets)))
    return out


# Two-sided 95% Student-t critical values by degrees of freedom.
_T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365,
        8: 2.306, 9: 2.262, 10: 2.228, 12: 2.179, 15: 2.131, 20: 2.086,
        25: 2.060, 30: 2.042, 40: 2.021, 60: 2.000, 120: 1.980}


def _t95(df: int) -> float:
    """Conservative 95% t critical value (next tabulated df at or below)."""
    if df >= 120:
        return 1.96 if df > 1000 else _T95[120]
    return _T95[max(k for k in _T95 if k <= df)]


def summarize(values) -> dict:
    """Mean, sample std and 95% t-interval half-width over seeds.

    Non-finite values (diverged seeds) make the mean ``inf``; ``n_finite``
    reports how many seeds are usable.
    """
    vals = [float(v) for v in values]
    finite = [v for v in vals if math.isfinite(v)]
    n = len(vals)
    if n == 0:
        return {"n": 0, "n_finite": 0, "mean": math.nan, "std": math.nan, "ci95": math.nan}
    if len(finite) < n:
        return {"n": n, "n_finite": len(finite), "mean": math.inf, "std": math.nan,
                "ci95": math.nan}
    mean = sum(vals) / n
    if n < 2:
        return {"n": n, "n_finite": n, "mean": mean, "std": math.nan, "ci95": math.nan}
    std = math.sqrt(sum((v - mean) ** 2 for v in vals) / (n - 1))
    return {"n": n, "n_finite": n, "mean": mean, "std": std,
            "ci95": _t95(n - 1) * std / math.sqrt(n)}


OBJECTIVES = ("final", "best")


def csv_column(csv_path: str, column: str) -> list[float]:
    """Values of one ``metrics.csv`` column in epoch order (unparseable
    entries become NaN; a missing file gives ``[]``)."""
    import csv
    if not os.path.exists(csv_path):
        return []
    out = []
    with open(csv_path, newline="") as f:
        for row in csv.DictReader(f):
            try:
                out.append(float(row[column]))
            except (KeyError, TypeError, ValueError):
                out.append(math.nan)
    return out


def final_and_best(values: list[float], mode: str) -> tuple[float, float]:
    """Last value and best finite value of a curve (``mode``: ``"min"`` or
    ``"max"``). Missing or non-finite values count as the worst possible."""
    worst = math.inf if mode == "min" else -math.inf
    finite = [v for v in values if math.isfinite(v)]
    final = values[-1] if values and math.isfinite(values[-1]) else worst
    if not finite:
        return final, worst
    return final, (min(finite) if mode == "min" else max(finite))


def aggregate_seeds(values, mode: str, how: str = "mean") -> float:
    """Combine per-seed objective values into one trial value.

    ``how``: ``"mean"``; ``"mean_std"`` — mean shifted by one sample std
    towards the worse side (penalizes configurations whose result depends on
    the seed); ``"worst"`` — the worst seed. Any non-finite seed (divergence)
    makes the result the worst possible value.
    """
    vals = [float(v) for v in values]
    worst = math.inf if mode == "min" else -math.inf
    if not vals or not all(math.isfinite(v) for v in vals):
        return worst
    sign = 1.0 if mode == "min" else -1.0          # +1: larger is worse
    if how == "worst":
        return max(vals) if mode == "min" else min(vals)
    mean = sum(vals) / len(vals)
    if how == "mean":
        return mean
    if how == "mean_std":
        std = (math.sqrt(sum((v - mean) ** 2 for v in vals) / (len(vals) - 1))
               if len(vals) > 1 else 0.0)
        return mean + sign * std
    raise ValueError(f"unknown seed aggregate '{how}'")


def run(
    run_config: RunConfig, dl_train, dl_val, group_name=None, trial=None, pruner=None,
    resume: bool = False, objective: str = "final", metric: str | None = None,
    direction: str | None = None, seed_aggregate: str = "mean",
):
    """Train every seed of ``run_config`` and return the trial objective.

    Args:
        objective: per-seed value — ``"final"``: ``metric`` at the last trained
            epoch (default; matches what a re-run produces); ``"best"``: its
            best value over the epochs (pairs with early stopping; also makes
            ``model.pt`` the best epoch). A diverged seed counts as the worst
            possible value.
        metric: ``"val_loss"`` or ``"val_<metric name>"`` of a configured
            metric; defaults to ``run_config.monitor``.
        direction: ``"minimize"``/``"maximize"``; must match the metric's own
            direction (defaults to it).
        seed_aggregate: ``"mean"``, ``"mean_std"`` or ``"worst"``, see
            :func:`aggregate_seeds`.
    """
    if objective not in OBJECTIVES:
        raise ValueError(f"objective must be one of {OBJECTIVES}, got '{objective}'")
    metric = metric or run_config.monitor
    mode = MetricRegistry(run_config.metrics).monitor_mode(metric)
    if direction is not None and direction != ("minimize" if mode == "min" else "maximize"):
        raise ValueError(
            f"direction '{direction}' contradicts metric '{metric}' (improves when {mode})"
        )
    project = run_config.project
    device = run_config.device
    seeds = run_config.seeds
    if not group_name:
        group_name = run_config.gen_group_name()
    tags = run_config.gen_tags()

    group_path = f"runs/{run_config.project}/{group_name}"
    if not os.path.exists(group_path):
        os.makedirs(group_path)
    run_config.to_yaml(f"{group_path}/config.yaml")

    # Register trial at the beginning if pruner exists. Pruner state is
    # rebuilt from the study storage first, so it is consistent across a
    # restarted study and across parallel workers sharing the storage.
    if pruner is not None and trial is not None:
        # set_max_epochs first: sync_with_study recomputes PFLs with it.
        if hasattr(pruner, "set_max_epochs"):
            pruner.set_max_epochs(run_config.epochs)
        if hasattr(pruner, "sync_with_study") and getattr(trial, "study", None) is not None:
            pruner.sync_with_study(trial.study)
        if hasattr(pruner, "register_trial"):
            pruner.register_trial(trial.number)

    # Create seed manifest for multi-seed resume support
    manifest = SeedManifest(group_path)

    # Create criterion from config
    criterion = run_config.create_criterion()
    use_wandb = run_config.wandb
    trial_finished = False  # True only if every seed ran to completion
    trial_diverged = False  # a seed ended with a non-finite loss

    try:
        for seed_idx, seed in enumerate(seeds):
            # Skip already-completed seeds
            if manifest.is_complete(seed):
                tqdm.write(f"Seed {seed} already complete, skipping")
                continue

            set_seed(seed)
            tc = run_config.training_config
            if tc.deterministic:
                torch.use_deterministic_algorithms(True, warn_only=True)

            model = run_config.create_model().to(device)
            optimizer = run_config.create_optimizer(model)
            scheduler = run_config.create_scheduler(optimizer)
            scaler = make_grad_scaler(tc.amp, device)

            run_name = f"{seed}"
            run_path = f"{group_path}/{run_name}"
            if not os.path.exists(run_path):
                os.makedirs(run_path)

            config_hash = compute_config_hash(run_config)

            # Resume from latest_model.pt if requested and present
            start_epoch = 0
            resumed_ckpt = None
            if resume:
                ckpt_path = find_resume_checkpoint(run_path)
                if ckpt_path is not None:
                    resumed_ckpt = load_checkpoint(
                        ckpt_path, model, optimizer, scheduler,
                        device=device, config_hash=config_hash, scaler=scaler,
                    )
                    start_epoch = int(resumed_ckpt["epoch"]) + 1
                    # Checkpoints are written in on_epoch_end, before
                    # Trainer.train calls scheduler.step() for that epoch, so
                    # the restored scheduler/optimizer LR is one step behind.
                    # Replay that step; the "lr_scheduler.step() before
                    # optimizer.step()" warning is about call order only.
                    with warnings.catch_warnings():
                        warnings.filterwarnings(
                            "ignore", message=r"Detected call of `lr_scheduler\.step\(\)`",
                        )
                        scheduler.step()
                    tqdm.write(
                        f"Resuming seed {seed} from epoch {start_epoch} "
                        f"(checkpoint val_loss={resumed_ckpt.get('val_loss', 'n/a')})"
                    )
                else:
                    tqdm.write(
                        f"--resume requested but no latest_model.pt at {run_path}; "
                        f"starting from scratch."
                    )

            if use_wandb:
                wandb.init(
                    project=project,
                    name=run_name,
                    group=group_name,
                    tags=tags,
                    config=run_config.gen_config(),
                )

            # Build callbacks list
            callbacks_list = [
                OptimizerModeCallback(),
                NaNDetectionCallback(),
                GradientMonitorCallback(),
                LossPredictionCallback(run_config.epochs),
                OverfitDetectionCallback(),
            ]
            callbacks_list.append(TUILoggingCallback())
            if use_wandb:
                callbacks_list.append(WandbLoggingCallback())
            # Always-on callbacks: CSV logging + latest full-state checkpoint
            callbacks_list.append(CSVLoggingCallback(
                f"{run_path}/metrics.csv",
                resume_from_epoch=start_epoch if resumed_ckpt is not None else None,
            ))

            early_stopping_cb = None
            if run_config.early_stopping_config and run_config.early_stopping_config.enabled:
                early_stopping_cb = EarlyStoppingCallback(
                    patience=run_config.early_stopping_config.patience,
                    mode=run_config.early_stopping_config.mode,
                    min_delta=run_config.early_stopping_config.min_delta,
                    monitor=run_config.monitor,
                )
                if resumed_ckpt is not None and "early_stopping_state" in resumed_ckpt:
                    early_stopping_cb.load_state_dict(
                        resumed_ckpt["early_stopping_state"]
                    )
                callbacks_list.append(early_stopping_cb)
            if trial is not None:
                # Reports to Optuna every epoch (global step = seed_idx * epochs
                # + epoch) and applies the pruner, if any.
                callbacks_list.append(PrunerCallback(
                    pruner, trial, seed, step_offset=seed_idx * run_config.epochs,
                    monitor=metric, maximize=mode == "max",
                ))

            # CheckpointManager controls best.pt + periodic snapshots (opt-in).
            ckpt_manager = None
            if run_config.checkpoint_config.enabled:
                ckpt_manager = CheckpointManager(
                    run_dir=run_path,
                    save_every_n=run_config.checkpoint_config.save_every_n_epochs,
                    keep_last_k=run_config.checkpoint_config.keep_last_k,
                    save_best=run_config.checkpoint_config.save_best,
                    monitor=run_config.checkpoint_config.monitor,
                    mode=run_config.checkpoint_config.mode,
                )
                if resumed_ckpt is not None and "best_value" in resumed_ckpt:
                    ckpt_manager.best_value = resumed_ckpt["best_value"]
                callbacks_list.append(CheckpointCallback(ckpt_manager, config_hash))

            callbacks_list.append(LatestModelCallback(
                f"{run_path}/latest_model.pt",
                config_hash=config_hash,
                checkpoint_manager=ckpt_manager,
            ))

            # model.pt from the best epoch: explicit option, or implied by the
            # "best" objective so the saved model matches the reported value.
            use_best = tc.restore_best_weights or objective == "best"
            best_path = f"{run_path}/best_weights.pt"
            if use_best:
                callbacks_list.append(BestWeightsCallback(
                    best_path, resume=resumed_ckpt is not None, monitor=metric, mode=mode,
                ))

            callback_runner = CallbackRunner(callbacks_list)

            if tc.compile:
                # In-place: state_dict keys stay unchanged (no "_orig_mod.").
                model.compile()

            trainer = Trainer(
                model,
                optimizer,
                scheduler,
                criterion=criterion,
                callbacks=callback_runner,
                device=device,
                grad_clip_norm=tc.grad_clip_norm,
                grad_accum_steps=tc.grad_accum_steps,
                amp=tc.amp,
                scaler=scaler,
                metrics=MetricRegistry(run_config.metrics) if run_config.metrics else None,
            )

            start_time = time.time()
            val_loss = trainer.train(
                dl_train, dl_val,
                epochs=run_config.epochs,
                start_epoch=start_epoch,
            )
            end_time = time.time()

            # No-op resume (start_epoch >= epochs): take val_loss from the
            # restored checkpoint so the manifest entry is meaningful.
            if (
                start_epoch >= run_config.epochs
                and resumed_ckpt is not None
                and "val_loss" in resumed_ckpt
            ):
                val_loss = float(resumed_ckpt["val_loss"])

            # Save model & configs. With best-weights restore, model.pt holds
            # the lowest-val_loss epoch. Otherwise, if training diverged
            # (non-finite loss), the in-memory weights may be corrupt: save the
            # last finite epoch from latest_model.pt (it skips non-finite epochs).
            diverged = math.isinf(val_loss) or math.isnan(val_loss)
            latest_path = f"{run_path}/latest_model.pt"
            if use_best and os.path.exists(best_path):
                best = torch.load(best_path, map_location=device, weights_only=False)
                model.load_state_dict(best["model_state_dict"])
                tqdm.write(
                    f"Seed {seed}: model.pt holds the best epoch ({best['epoch']}, "
                    f"val_loss={best['val_loss']:.6g})"
                )
            elif diverged and os.path.exists(latest_path):
                good = torch.load(latest_path, map_location=device, weights_only=False)
                model.load_state_dict(good["model_state_dict"])
                tqdm.write(
                    f"Seed {seed} diverged; model.pt holds the last finite "
                    f"epoch ({good['epoch']})"
                )
            if (not diverged or os.path.exists(latest_path)
                    or (use_best and os.path.exists(best_path))):
                atomic_torch_save(model.state_dict(), f"{run_path}/model.pt")
            else:
                tqdm.write(
                    f"Seed {seed} diverged before any finite epoch; "
                    "model.pt not written"
                )

            # Save provenance
            save_provenance(run_path, run_config, model, device, start_time, end_time)

            # Mark seed as complete with the final/best value of the objective
            # metric from the full CSV history (kept across --resume). A
            # diverged seed counts as the worst possible value.
            worst = math.inf if mode == "min" else -math.inf
            if math.isfinite(val_loss):
                final_m, best_m = final_and_best(
                    csv_column(f"{run_path}/metrics.csv", metric), mode)
                best_val_loss = final_and_best(
                    csv_column(f"{run_path}/metrics.csv", "val_loss"), "min")[1]
            else:
                final_m = best_m = worst
                best_val_loss = math.inf
            manifest.mark_complete(seed, val_loss, metrics={
                "best_val_loss": best_val_loss,
                f"final_{metric}": final_m,
                f"best_{metric}": best_m,
            })

            if use_wandb:
                wandb.finish()

            # A diverged seed ends the trial (objective = inf). Its curve was
            # cut at the divergence and only holds the finite epochs before
            # it, so the trial must not feed the pruner's top-k statistics.
            if math.isinf(val_loss):
                trial_diverged = True
                break

        trial_finished = not trial_diverged

    except optuna.TrialPruned:
        if use_wandb:
            wandb.finish()
        raise
    except Exception as e:
        # Re-raise the original error so the real traceback is visible.
        # In HPO mode, study.optimize(catch=(RuntimeError,)) records
        # config-dependent failures (e.g. CUDA OOM) as FAIL trials and
        # continues; programming errors still stop the study.
        tqdm.write(f"Error during training: {type(e).__name__}: {e}")
        if use_wandb:
            wandb.finish(exit_code=1)
        raise
    finally:
        # Notify the pruner once per trial. Only trials whose seeds all ran
        # to the end feed the pruner's statistics; pruned/failed trials are
        # discarded so their truncated loss curves don't skew the threshold.
        if pruner is not None and trial is not None:
            if trial_finished and hasattr(pruner, "export_trial"):
                curves = pruner.export_trial(trial.number)
                if curves:
                    trial.set_user_attr(pruner.STORAGE_ATTR, curves)
            if trial_finished and hasattr(pruner, "complete_trial"):
                pruner.complete_trial(trial.number)
            elif not trial_finished and hasattr(pruner, "discard_trial"):
                pruner.discard_trial(trial.number)

    values = manifest.get_values(f"{objective}_{metric}")
    return aggregate_seeds(values, mode, seed_aggregate)


SPLITS = ("train", "val", "test")


def evaluate_group(project, group_name, split="test", device="cpu", seeds=None,
                   splits=None) -> dict:
    """Evaluate every seed's ``model.pt`` of a run group on one data split.

    Uses the group's own ``config.yaml`` (criterion, metrics, data function).
    ``splits`` may pass pre-loaded ``(train, val, test)`` datasets to avoid
    reloading data for many groups. Returns per-seed results and a
    mean / std / 95% CI summary of the loss and each metric.
    """
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got '{split}'")
    config = RunConfig.from_yaml(f"runs/{project}/{group_name}/config.yaml")
    datasets = dict(zip(SPLITS, splits if splits is not None else config.load_splits()))
    dataset = datasets[split]
    if dataset is None:
        raise ValueError(
            f"data function '{config.data}' returns no test split; return "
            "(train, val, test) to evaluate on held-out data"
        )
    per_seed = {
        str(seed): _evaluate_saved(project, group_name, seed, dataset, device)
        for seed in (seeds if seeds is not None else config.seeds)
    }
    return {"project": project, "group": group_name, "split": split,
            "n_samples": len(dataset), "seeds": per_seed,
            "summary": _summarize_results(per_seed)}


def fresh_seeds(n: int, exclude, salt: int) -> list[int]:
    """``n`` deterministic seeds derived from ``salt`` and disjoint from ``exclude``."""
    rng = random.Random(1_000_003 * (int(salt) + 1))
    excluded = set(int(s) for s in exclude)
    out = []
    while len(out) < n:
        s = rng.randrange(1, 2**31 - 1)
        if s not in excluded and s not in out:
            out.append(s)
    return out


def _cv_folds(ds_train, ds_val, k: int, seed: int):
    """``k`` (train, val) folds over train+val, deterministic in ``seed``.

    Subsets of the same base dataset (the usual ``random_split`` output) are
    merged into one ``Subset`` so tensor data keeps the fast loader path.
    """
    from torch.utils.data import ConcatDataset, Subset
    if (isinstance(ds_train, Subset) and isinstance(ds_val, Subset)
            and ds_train.dataset is ds_val.dataset):
        base = ds_train.dataset
        pool = list(ds_train.indices) + list(ds_val.indices)
    else:
        base = ConcatDataset([ds_train, ds_val])
        pool = list(range(len(base)))
    perm = torch.randperm(len(pool), generator=torch.Generator().manual_seed(seed)).tolist()
    shuffled = [pool[i] for i in perm]
    folds = [shuffled[f::k] for f in range(k)]
    return [
        (Subset(base, [i for g, fold in enumerate(folds) if g != f for i in fold]),
         Subset(base, folds[f]))
        for f in range(k)
    ]


def _seed_spread(values, mode: str) -> float:
    """How far the worst seed is from the median, relative to the median
    (``inf`` when a seed diverged)."""
    vals = sorted(float(v) for v in values)
    if not vals or not all(math.isfinite(v) for v in vals):
        return math.inf
    n = len(vals)
    median = vals[n // 2] if n % 2 else 0.5 * (vals[n // 2 - 1] + vals[n // 2])
    worst = vals[-1] if mode == "min" else vals[0]
    return abs(worst - median) / abs(median) if median != 0 else math.inf


UNSTABLE_SPREAD = 1.0  # worst seed more than 2x as far off as the median value


def _evaluate_saved(project, group, seed, dataset, device):
    """Evaluate ``runs/<project>/<group>/<seed>/model.pt`` (None if absent,
    i.e. the seed diverged before any finite epoch) with its own config."""
    if not os.path.exists(f"runs/{project}/{group}/{seed}/model.pt"):
        return None
    model, config = load_model(project, group, seed)
    return evaluate_model(model.to(device), dataset, config.create_criterion(),
                          device=device, batch_size=config.batch_size,
                          metric_names=config.metrics)


def _summarize_results(per_unit: dict) -> dict:
    """mean/std/CI per key over seed or fold results (missing = diverged)."""
    results = list(per_unit.values())
    present = next((r for r in results if r is not None), {})
    keys = ["loss"] + [m for m in present if m not in ("loss", "n")]
    return {k: summarize([r[k] if r is not None else math.inf for r in results])
            for k in keys}


def finalize_study(base_config: RunConfig, opt_config, study, top_k: int = 3,
                   seeds=None, n_seeds: int = 5, device=None, out_path=None,
                   cv_folds: int = 0) -> dict:
    """Re-train the top-k HPO trials on fresh seeds, select one, test it.

    The study's best value is the best over many noisy trials evaluated on
    the same seeds and the same validation split, so it is optimistically
    biased (winner's curse). For each of the ``top_k`` completed trials this
    re-trains the configuration with seeds the study never used (project
    ``<project>_Final``) and scores it on validation data with the study's
    ``metric``, ``direction`` and ``seed_aggregate``. The best score is
    selected, and **only the selected trial** is evaluated on the test split,
    so the test estimate cannot leak into the choice.

    ``cv_folds=K`` (K >= 2) replaces the fixed validation split by K-fold
    cross-validation over train+val: fold ``f`` trains on the other folds with
    fresh seed ``f`` and scores on fold ``f``, so every train+val sample
    contributes to the selection score. Candidates whose worst seed/fold is
    far off the median (``seed_spread > 1``) are flagged ``unstable``.

    Re-running resumes completed seeds. The report is written to
    ``out_path`` (default ``runs/<project>_Final/finalize_<study>.json``).
    """
    import json
    metric = opt_config.metric
    mode = MetricRegistry(base_config.metrics).monitor_mode(metric)
    key = "loss" if metric == "val_loss" else metric[len("val_"):]
    worst = math.inf if mode == "min" else -math.inf
    better = (lambda a, b: a < b) if mode == "min" else (lambda a, b: a > b)

    complete = [
        t for t in study.get_trials(deepcopy=False, states=(optuna.trial.TrialState.COMPLETE,))
        if t.value is not None and math.isfinite(t.value)
    ]
    if not complete:
        raise ValueError(f"study '{study.study_name}' has no finite COMPLETE trials")
    ranked = sorted(complete, key=lambda t: t.value, reverse=mode == "max")[:top_k]
    if cv_folds == 1 or cv_folds < 0:
        raise ValueError("cv_folds must be 0 (fixed validation split) or >= 2")
    n_needed = cv_folds if cv_folds else n_seeds
    seeds = list(seeds) if seeds else fresh_seeds(n_needed, base_config.seeds, opt_config.seed)
    if cv_folds and len(seeds) < cv_folds:
        raise ValueError(f"cv_folds={cv_folds} needs {cv_folds} seeds, got {len(seeds)}")
    overlap = set(seeds) & set(base_config.seeds)
    if overlap:
        raise ValueError(f"finalize seeds must be fresh; {sorted(overlap)} were used in the study")

    project = f"{base_config.project}_Final"
    splits = base_config.load_splits()
    eval_device = device or base_config.device
    folds = _cv_folds(splits[0], splits[1], cv_folds, opt_config.seed) if cv_folds else None
    if not folds:
        dl_train, dl_val = build_dataloaders(base_config, splits[0], splits[1])

    candidates = []
    for t in ranked:
        cfg = opt_config.trial_run_config(base_config, opt_config.params_of(t), project)
        if device:
            cfg = cfg.with_overrides(device=device)
        group = f"{cfg.gen_group_name()}[t{t.number}]"
        if folds:
            groups, per_unit = [], {}
            for f, (ds_tr, ds_va) in enumerate(folds):
                cfg_f = cfg.with_overrides(seeds=[seeds[f]])
                group_f = f"{group}[cv{f}]"
                run(cfg_f, *build_dataloaders(cfg_f, ds_tr, ds_va), group_name=group_f,
                    **opt_config.run_kwargs())
                groups.append(group_f)
                per_unit[f"fold{f}"] = _evaluate_saved(project, group_f, seeds[f], ds_va,
                                                       eval_device)
        else:
            cfg = cfg.with_overrides(seeds=seeds)
            run(cfg, dl_train, dl_val, group_name=group, **opt_config.run_kwargs())
            groups = [group]
            per_unit = evaluate_group(project, group, "val", eval_device, seeds, splits)["seeds"]
        values = [r[key] if r is not None else worst for r in per_unit.values()]
        score = aggregate_seeds(values, mode, opt_config.seed_aggregate)
        spread = _seed_spread(values, mode)
        candidates.append({
            "trial": t.number, "hpo_value": t.value, "params": t.params, "groups": groups,
            "val": {"per_seed" if not folds else "per_fold": per_unit,
                    "summary": summarize(values)},
            "val_score": score,
            # > 0: the HPO value was optimistic (same metric and aggregation)
            "optimism": (score - t.value) if mode == "min" else (t.value - score),
            "seed_spread": spread,
            "unstable": spread > UNSTABLE_SPREAD,
        })

    selected = candidates[0]
    for c in candidates[1:]:
        if better(c["val_score"], selected["val_score"]):
            selected = c

    # Test split: only the selected trial, once.
    selected_test = None
    if splits[2] is not None:
        if folds:
            per_fold = {f"fold{f}": _evaluate_saved(project, g, seeds[f], splits[2], eval_device)
                        for f, g in enumerate(selected["groups"])}
            selected_test = {"per_fold": per_fold, "summary": _summarize_results(per_fold)}
        else:
            selected_test = evaluate_group(project, selected["groups"][0], "test",
                                           eval_device, seeds, splits)

    report = {
        "study": study.study_name, "project": project, "objective": opt_config.objective,
        "metric": metric, "direction": opt_config.direction,
        "seed_aggregate": opt_config.seed_aggregate, "cv_folds": cv_folds,
        "seeds": seeds, "hpo_seeds": list(base_config.seeds),
        "has_test_split": splits[2] is not None,
        "selected_trial": selected["trial"],
        "selected_test": selected_test,
        "candidates": candidates,
    }
    out_path = out_path or f"runs/{project}/finalize_{study.study_name}.json"
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2, default=str)
    report["path"] = out_path
    return report


# ┌──────────────────────────────────────────────────────────┐
#  For Analyze
# └──────────────────────────────────────────────────────────┘
def select_project():
    runs_path = "runs/"
    projects = [
        d for d in os.listdir(runs_path) if os.path.isdir(os.path.join(runs_path, d))
    ]
    projects.sort()
    if not projects:
        raise ValueError(f"No projects found in {runs_path}")

    selected_project = beaupy.select(projects)
    return selected_project


def select_group(project):
    runs_path = f"runs/{project}"
    groups = [
        d for d in os.listdir(runs_path) if os.path.isdir(os.path.join(runs_path, d))
    ]
    groups.sort()
    if not groups:
        raise ValueError(f"No run groups found in {runs_path}")

    selected_group = beaupy.select(groups)
    return selected_group


def select_seed(project, group_name):
    group_path = f"runs/{project}/{group_name}"
    seeds = [
        d for d in os.listdir(group_path) if os.path.isdir(os.path.join(group_path, d))
    ]
    seeds.sort()
    if not seeds:
        raise ValueError(f"No seeds found in {group_path}")

    selected_seed = beaupy.select(seeds)
    return selected_seed


def select_device():
    devices = ["cpu"] + [f"cuda:{i}" for i in range(torch.cuda.device_count())]
    selected_device = beaupy.select(devices)
    return selected_device


def load_model(project, group_name, seed, weights_only=True):
    """
    Load a trained model and its configuration.

    Args:
        project (str): The name of the project.
        group_name (str): The name of the run group.
        seed (str): The seed of the specific run.
        weights_only (bool, optional): If True, only load the model weights without loading the entire pickle file.
                                       This can be faster and use less memory. Defaults to True.

    Returns:
        tuple: A tuple containing the loaded model and its configuration.

    Raises:
        FileNotFoundError: If the config or model file is not found.

    Example usage:
        # Load full model
        model, config = load_model("MyProject", "experiment1", "seed42")

        # Load only weights (faster and uses less memory)
        model, config = load_model("MyProject", "experiment1", "seed42", weights_only=True)
    """
    config_path = f"runs/{project}/{group_name}/config.yaml"
    model_path = f"runs/{project}/{group_name}/{seed}/model.pt"

    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file not found for {project}/{group_name}")
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model file not found for {project}/{group_name}/{seed}"
        )

    config = RunConfig.from_yaml(config_path)
    model = config.create_model()

    # Use weights_only option in torch.load
    state_dict = torch.load(model_path, map_location="cpu", weights_only=weights_only)
    model.load_state_dict(state_dict)

    return model, config


def load_study(project, study_name):
    """
    Load the best study from an optimization run.

    Args:
        project (str): The name of the project.
        study_name (str): The name of the study.

    Returns:
        optuna.Study: The loaded study object.
    """
    study = optuna.load_study(study_name=study_name, storage=f"sqlite:///{project}.db")
    return study


def load_best_model(project, study_name, weights_only=True):
    """
    Load the best model and its configuration from an optimization study.

    Args:
        project (str): The name of the project.
        study_name (str): The name of the study.

    Returns:
        tuple: A tuple containing the loaded model, its configuration, and the best trial number.
    """
    study = load_study(project, study_name)
    best_trial = study.best_trial
    project_name = project
    group_name = best_trial.user_attrs["group_name"]

    # Select Seed
    seed = select_seed(project_name, group_name)
    best_model, best_config = load_model(
        project_name, group_name, seed, weights_only=weights_only
    )

    return best_model, best_config
