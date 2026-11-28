from __future__ import annotations
from typing import TYPE_CHECKING, Any
import csv
import io
import math

if TYPE_CHECKING:
    from util import Trainer

class TrainingCallback:
    """Base class for training callbacks. Override methods to add behavior."""
    priority: int = 100  # lower number = earlier execution

    def on_train_begin(self, trainer: Trainer, **kwargs: Any) -> None: pass
    def on_train_epoch_begin(self, trainer: Trainer, epoch: int, **kwargs: Any) -> None: pass
    def on_train_step_end(self, trainer: Trainer, batch_idx: int, loss: float, **kwargs: Any) -> None: pass
    def on_val_begin(self, trainer: Trainer, epoch: int, **kwargs: Any) -> None: pass
    def on_val_end(self, trainer: Trainer, epoch: int, val_loss: float, metrics: dict, **kwargs: Any) -> None: pass
    def on_epoch_end(self, trainer: Trainer, epoch: int, train_loss: float, val_loss: float, metrics: dict, **kwargs: Any) -> None: pass
    def on_train_end(self, trainer: Trainer, **kwargs: Any) -> None: pass


class CallbackRunner:
    """Manages and dispatches events to callbacks in priority order."""
    def __init__(self, callbacks: list[TrainingCallback] | None = None):
        self.callbacks = sorted(callbacks or [], key=lambda c: c.priority)

    def add(self, callback: TrainingCallback) -> None:
        self.callbacks.append(callback)
        self.callbacks.sort(key=lambda c: c.priority)

    def fire(self, event: str, **kwargs: Any) -> None:
        for cb in self.callbacks:
            method = getattr(cb, event, None)
            if method:
                method(**kwargs)


class OptimizerModeCallback(TrainingCallback):
    """Switches optimizer train/eval mode for SPlus and ScheduleFree optimizers."""
    priority = 10  # Run early

    def on_train_epoch_begin(self, trainer, epoch, **kwargs):
        if hasattr(trainer.optimizer, 'train') and callable(getattr(trainer.optimizer, 'train')):
            # Only call if it's an optimizer method, not the Module.train()
            if not isinstance(trainer.optimizer, type(trainer.model)):
                trainer.optimizer.train()

    def on_val_begin(self, trainer, epoch, **kwargs):
        if hasattr(trainer.optimizer, 'eval') and callable(getattr(trainer.optimizer, 'eval')):
            if not isinstance(trainer.optimizer, type(trainer.model)):
                trainer.optimizer.eval()


class EarlyStoppingCallback(TrainingCallback):
    """Early stopping on the run's monitor (``val_loss`` or ``val_<metric>``)."""
    priority = 90

    def __init__(self, patience: int = 10, mode: str = "min", min_delta: float = 0.0001,
                 monitor: str = "val_loss"):
        self.patience = patience
        self.mode = mode
        self.min_delta = min_delta
        self.monitor = monitor
        self.counter = 0
        self.best_value: float | None = None
        self.should_stop = False

    def on_val_end(self, trainer, epoch, val_loss, metrics, **kwargs):
        from metrics import monitor_value
        value = monitor_value(self.monitor, val_loss, metrics)
        if self.best_value is None:
            self.best_value = value
            return

        # Relative threshold scaled by |best| so it is correct for negative
        # losses/metrics too (e.g. NLL). Strict comparison: an exact tie is
        # not an improvement, so a flat plateau still exhausts patience.
        margin = self.min_delta * abs(self.best_value)
        if self.mode == "min":
            improved = value < self.best_value - margin
        else:
            improved = value > self.best_value + margin

        if improved:
            self.best_value = value
            self.counter = 0
        else:
            self.counter += 1

        if self.counter >= self.patience:
            self.should_stop = True

    def state_dict(self) -> dict:
        return {
            "counter": self.counter,
            "best_value": self.best_value,
            "should_stop": self.should_stop,
        }

    def load_state_dict(self, state: dict) -> None:
        self.counter = state["counter"]
        self.best_value = state["best_value"]
        self.should_stop = state["should_stop"]


class WandbLoggingCallback(TrainingCallback):
    """Logs metrics to Weights & Biases."""
    priority = 80

    def on_epoch_end(self, trainer, epoch, train_loss, val_loss, metrics, **kwargs):
        import wandb
        log_dict = {
            "train_loss": train_loss,
            "val_loss": val_loss,
            "lr": trainer.optimizer.param_groups[0]["lr"],
        }
        log_dict.update(metrics)

        if hasattr(trainer, '_max_grad_norm') and trainer._max_grad_norm is not None:
            log_dict["max_grad_norm"] = trainer._max_grad_norm

        if hasattr(trainer, '_overfit_gap_ratio') and trainer._overfit_gap_ratio is not None:
            log_dict["overfit_gap_ratio"] = trainer._overfit_gap_ratio

        if hasattr(trainer, '_loss_prediction') and trainer._loss_prediction is not None:
            log_dict["predicted_final_loss"] = trainer._loss_prediction

        wandb.log(log_dict)


class PrunerCallback(TrainingCallback):
    """Reports the study metric to Optuna and raises TrialPruned if needed.

    Every epoch the value of ``monitor`` (``val_loss`` or ``val_<metric>``)
    is recorded with ``trial.report`` at a global step ``step_offset + epoch``
    (``step_offset = seed_index * epochs``), so the intermediate values of all
    seeds are visible in Optuna's storage and the same step means the same
    seed/epoch across trials.

    Pruning decision:
      * template pruners (``pruner.PFLPruner`` or any ``BasePruner``
        subclass) — ``pruner.report(...)`` + ``pruner.should_prune()``. They
        minimize, so a ``maximize`` study reports the negated value; a
        non-finite ``val_loss`` (divergence) is reported as ``inf``;
      * native Optuna pruners (``optuna.pruners.*``, passed to the study) —
        ``trial.should_prune()`` on the raw value and the study direction.
    """
    priority = 85

    def __init__(self, pruner, trial, seed, step_offset: int = 0,
                 monitor: str = "val_loss", maximize: bool = False):
        self.pruner = pruner
        self.trial = trial
        self.seed = seed
        self.step_offset = step_offset
        self.monitor = monitor
        self.maximize = maximize

    def on_val_end(self, trainer, epoch, val_loss, metrics, **kwargs):
        import optuna
        from metrics import monitor_value
        if self.trial is None:
            return
        value = float(monitor_value(self.monitor, val_loss, metrics))
        self.trial.report(value, step=self.step_offset + epoch)

        if self.pruner is None:
            return
        if isinstance(self.pruner, optuna.pruners.BasePruner):
            if self.trial.should_prune():
                raise optuna.TrialPruned()
            return
        if not math.isfinite(val_loss):
            value = math.inf
        elif self.maximize:
            value = -value
        self.pruner.report(
            trial_id=self.trial.number,
            seed=self.seed,
            epoch=epoch,
            value=value,
        )
        if self.pruner.should_prune():
            raise optuna.TrialPruned()


class LossPredictionCallback(TrainingCallback):
    """Tracks validation losses and computes predicted final loss."""
    priority = 70

    def __init__(self, max_epochs: int):
        self.val_losses: list[float] = []
        self.max_epochs = max_epochs

    def on_val_end(self, trainer, epoch, val_loss, metrics, **kwargs):
        self.val_losses.append(val_loss)
        if epoch >= 10:
            from util import predict_final_loss
            trainer._loss_prediction = predict_final_loss(self.val_losses, self.max_epochs)
        else:
            trainer._loss_prediction = None


def _trainer_scaler(trainer):
    """The trainer's fp16 GradScaler, or None (any other object is ignored)."""
    import torch
    scaler = getattr(trainer, "scaler", None)
    return scaler if isinstance(scaler, torch.amp.GradScaler) else None


def _losses_finite(train_loss: float, val_loss: float) -> bool:
    return math.isfinite(train_loss) and math.isfinite(val_loss)


class NaNDetectionCallback(TrainingCallback):
    """Detects non-finite (NaN or Inf) losses and signals training to stop."""
    priority = 5  # Run very early

    def __init__(self):
        self.nan_detected = False

    def on_epoch_end(self, trainer, epoch, train_loss, val_loss, metrics, **kwargs):
        if not _losses_finite(train_loss, val_loss):
            from tqdm import tqdm
            tqdm.write(
                f"Early stopping due to non-finite loss "
                f"(train={train_loss}, val={val_loss})"
            )
            self.nan_detected = True


class GradientMonitorCallback(TrainingCallback):
    """Monitors total gradient norms to detect exploding gradients.

    Uses the per-optimizer-step norms the ``Trainer`` keeps on device
    (``trainer.step_grad_norms``) and syncs **once per epoch**. When the
    trainer recorded none (no such attribute, or a subclass whose own
    ``train_epoch`` bypasses ``Trainer._optimizer_step``), the norm is computed
    here after each step instead, still on device (no per-parameter
    ``.item()``).
    """
    priority = 12  # After OptimizerModeCallback (10)

    def __init__(self, warn_threshold: float = 1e4):
        self.warn_threshold = warn_threshold
        self._fallback_norms: list = []
        self.epoch_max_grad_norms: list[float] = []

    def on_train_epoch_begin(self, trainer, epoch, **kwargs):
        self._fallback_norms = []

    def on_train_step_end(self, trainer, batch_idx, loss, **kwargs):
        if getattr(trainer, "step_grad_norms", None):
            return  # Trainer already records the norm of every optimizer step
        import torch
        grads = [p.grad for p in trainer.model.parameters() if p.grad is not None]
        if grads:
            self._fallback_norms.append(torch.nn.utils.get_total_norm(grads).detach())

    def on_epoch_end(self, trainer, epoch, train_loss, val_loss, metrics, **kwargs):
        import torch
        # Trainer norms win when present; fallback entries recorded before the
        # trainer's first optimizer step (grad accumulation) are discarded.
        norms = getattr(trainer, "step_grad_norms", None) or self._fallback_norms
        if norms:
            stacked = torch.stack([n.float() for n in norms])
            max_norm, n_over = torch.stack(
                [stacked.max(), (stacked > self.warn_threshold).sum().float()]
            ).tolist()  # single host sync
        else:
            max_norm, n_over = 0.0, 0
        if n_over:
            from tqdm import tqdm
            tqdm.write(
                f"[GradientMonitor] epoch {epoch}: max grad norm {max_norm:.2e} "
                f"exceeds threshold {self.warn_threshold:.2e} "
                f"in {int(n_over)}/{len(norms)} steps"
            )
        self.epoch_max_grad_norms.append(max_norm)
        trainer._max_grad_norm = max_norm


class OverfitDetectionCallback(TrainingCallback):
    """Detects overfitting by monitoring train/val loss divergence."""
    priority = 75  # After LossPredictionCallback (70)

    def __init__(self, warmup_epochs: int = 5, window_size: int = 5):
        self.warmup_epochs = warmup_epochs
        self.window_size = window_size
        self.train_losses: list[float] = []
        self.val_losses: list[float] = []
        self.overfit_detected = False

    def on_epoch_end(self, trainer, epoch, train_loss, val_loss, metrics, **kwargs):
        self.train_losses.append(train_loss)
        self.val_losses.append(val_loss)

        if epoch < self.warmup_epochs or len(self.train_losses) < self.window_size:
            trainer._overfit_gap_ratio = None
            return

        recent_train = self.train_losses[-self.window_size:]
        recent_val = self.val_losses[-self.window_size:]

        # Detect sustained divergence: train decreasing AND val increasing
        train_decreasing = all(
            recent_train[i] >= recent_train[i + 1]
            for i in range(len(recent_train) - 1)
        )
        val_increasing = all(
            recent_val[i] <= recent_val[i + 1]
            for i in range(len(recent_val) - 1)
        )

        if train_decreasing and val_increasing:
            self.overfit_detected = True
            gap_ratio = recent_val[-1] / recent_train[-1] if recent_train[-1] > 0 else float("inf")
            from tqdm import tqdm
            tqdm.write(
                f"[OverfitDetection] epoch {epoch}: "
                f"train_loss decreasing, val_loss increasing "
                f"(gap ratio: {gap_ratio:.2f})"
            )
            trainer._overfit_gap_ratio = gap_ratio
        else:
            trainer._overfit_gap_ratio = None


class CheckpointCallback(TrainingCallback):
    """Saves periodic and best-model checkpoints during training."""
    priority = 95  # After early stopping check

    def __init__(self, checkpoint_manager, config_hash: str = ""):
        self.checkpoint_manager = checkpoint_manager
        self.config_hash = config_hash

    def on_epoch_end(self, trainer, epoch, train_loss, val_loss, metrics, **kwargs):
        if not _losses_finite(train_loss, val_loss):
            return  # never checkpoint a diverged state
        early_stopping_state = None
        for cb in trainer.callbacks.callbacks:
            if isinstance(cb, EarlyStoppingCallback):
                early_stopping_state = cb.state_dict()
                break
        from metrics import monitor_value
        manager = self.checkpoint_manager
        manager.maybe_save(
            epoch, trainer.model, trainer.optimizer, trainer.scheduler,
            val_loss, metrics, early_stopping_state, self.config_hash,
            scaler=_trainer_scaler(trainer),
            monitor_value=monitor_value(manager.monitor, val_loss, metrics),
        )


class CSVLoggingCallback(TrainingCallback):
    """Logs metrics to a CSV file every epoch (always active).

    Handles dynamic columns: if new metrics appear mid-training,
    the CSV is rewritten with the expanded header and all prior rows.
    """
    priority = 81

    def __init__(self, csv_path: str, resume_from_epoch: int | None = None):
        """
        Args:
            csv_path: Destination CSV file.
            resume_from_epoch: When resuming, the first epoch that will be
                (re)trained. Existing rows with ``epoch < resume_from_epoch``
                are kept; rows at or after it are dropped because those
                epochs will be re-run. ``None`` (fresh run) overwrites any
                existing file on the first write.
        """
        self.csv_path = csv_path
        self._fieldnames: list[str] = []
        self._rows: list[dict] = []
        if resume_from_epoch is not None:
            self._load_existing(resume_from_epoch)

    def _load_existing(self, resume_from_epoch: int) -> None:
        import os
        if not os.path.exists(self.csv_path):
            return
        with open(self.csv_path, "r", newline="") as f:
            reader = csv.DictReader(f)
            self._fieldnames = list(reader.fieldnames or [])
            for row in reader:
                try:
                    if int(row["epoch"]) < resume_from_epoch:
                        self._rows.append(row)
                except (KeyError, TypeError, ValueError):
                    continue
        # Rewrite immediately so the file never holds rows for epochs that
        # are about to be re-trained (even if the next epoch crashes).
        self._flush_all()

    def _collect_metrics(self, trainer, epoch, train_loss, val_loss, metrics):
        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "lr": trainer.optimizer.param_groups[0]["lr"],
        }
        row.update(metrics)
        grad = getattr(trainer, '_max_grad_norm', None)
        if grad is not None:
            row["max_grad_norm"] = grad
        gap = getattr(trainer, '_overfit_gap_ratio', None)
        if gap is not None:
            row["overfit_gap_ratio"] = gap
        pred = getattr(trainer, '_loss_prediction', None)
        if pred is not None:
            row["predicted_final_loss"] = pred
        return row

    def on_epoch_end(self, trainer, epoch, train_loss, val_loss, metrics, **kwargs):
        row = self._collect_metrics(trainer, epoch, train_loss, val_loss, metrics)
        new_keys = [k for k in row if k not in self._fieldnames]
        self._rows.append(row)

        if new_keys:
            # New columns appeared — expand header and rewrite everything
            self._fieldnames.extend(new_keys)
            self._flush_all()
        else:
            # Fast path — append one row
            with open(self.csv_path, "a", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=self._fieldnames, restval="")
                writer.writerow(row)

    def _flush_all(self):
        """Rewrite the entire CSV with the current (possibly expanded) header."""
        with open(self.csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=self._fieldnames, restval="")
            writer.writeheader()
            writer.writerows(self._rows)


class TUILoggingCallback(TrainingCallback):
    """Agent-friendly terminal logging (replaces wandb)."""
    priority = 80

    def on_train_begin(self, trainer, **kwargs):
        from tqdm import tqdm
        epochs = kwargs.get("epochs", "?")
        tqdm.write(f"{'='*60}")
        tqdm.write(f"Training started  |  epochs: {epochs}")
        tqdm.write(f"{'='*60}")

    def on_epoch_end(self, trainer, epoch, train_loss, val_loss, metrics, **kwargs):
        from tqdm import tqdm
        parts = [
            f"[{epoch+1:>4d}/{trainer._total_epochs}]",
            f"train: {train_loss:.4e}",
            f"val: {val_loss:.4e}",
            f"lr: {trainer.optimizer.param_groups[0]['lr']:.4e}",
        ]
        for k, v in metrics.items():
            if isinstance(v, float):
                parts.append(f"{k}: {v:.4e}")

        if hasattr(trainer, '_max_grad_norm') and trainer._max_grad_norm is not None:
            parts.append(f"grad: {trainer._max_grad_norm:.2e}")
        if hasattr(trainer, '_loss_prediction') and trainer._loss_prediction is not None:
            parts.append(f"pred: {trainer._loss_prediction:.4e}")

        tqdm.write(" | ".join(parts))

    def on_train_end(self, trainer, **kwargs):
        from tqdm import tqdm
        tqdm.write(f"{'='*60}")
        tqdm.write("Training complete")
        tqdm.write(f"{'='*60}")


class LatestModelCallback(TrainingCallback):
    """Saves a full training-state checkpoint to ``latest_model.pt`` every epoch.

    Captures model + optimizer + scheduler + RNG + early-stopping state so
    training can be resumed from this file. Always active regardless of
    ``checkpoint_config``. Epochs with a non-finite loss are skipped, so the
    file always holds the last finite state.
    """
    priority = 96

    def __init__(self, save_path: str, config_hash: str = "",
                 checkpoint_manager=None):
        self.save_path = save_path
        self.config_hash = config_hash
        self.checkpoint_manager = checkpoint_manager

    def on_epoch_end(self, trainer, epoch, train_loss, val_loss, metrics, **kwargs):
        from checkpoint import save_checkpoint

        if not _losses_finite(train_loss, val_loss):
            # Keep the last finite state on disk so --resume and model.pt
            # never pick up NaN/Inf weights.
            return

        early_stopping_state = None
        for cb in trainer.callbacks.callbacks:
            if isinstance(cb, EarlyStoppingCallback):
                early_stopping_state = cb.state_dict()
                break

        best_value = (
            self.checkpoint_manager.best_value
            if self.checkpoint_manager is not None else None
        )

        save_checkpoint(
            self.save_path, trainer.model, trainer.optimizer, trainer.scheduler,
            epoch, val_loss, metrics,
            early_stopping_state=early_stopping_state,
            best_value=best_value,
            config_hash=self.config_hash,
            scaler=_trainer_scaler(trainer),
        )


class BestWeightsCallback(TrainingCallback):
    """Keeps the model weights of the best epoch (by ``monitor``) on disk.

    Writes ``{"epoch", "monitor", "value", "val_loss", "model_state_dict"}``
    to ``save_path`` (atomically) whenever the monitored value (``val_loss``
    or ``val_<metric>``, improving in direction ``mode``) beats the best so
    far on a finite epoch. ``run()`` uses it to write ``model.pt`` from the
    best epoch when ``training_config.restore_best_weights`` is set or the
    objective is ``"best"``, so the saved model is the one the reported value
    belongs to. The file persists across ``--resume``; a fresh run, or a file
    written for another monitor, starts over.
    """
    # Before LatestModelCallback (96): a crash between the two writes then
    # re-trains that epoch on resume instead of losing a best-epoch update.
    priority = 93

    def __init__(self, save_path: str, resume: bool = False,
                 monitor: str = "val_loss", mode: str = "min"):
        import os
        import torch
        self.save_path = save_path
        self.monitor = monitor
        self.sign = 1.0 if mode == "min" else -1.0   # compare in "lower is better"
        self.best_value = math.inf                   # signed
        self.best_epoch: int | None = None
        if os.path.exists(save_path):
            state = (torch.load(save_path, map_location="cpu", weights_only=False)
                     if resume else None)
            if state is not None and state.get("monitor", "val_loss") == monitor:
                self.best_value = self.sign * float(state.get("value", state["val_loss"]))
                self.best_epoch = int(state["epoch"])
            else:
                os.remove(save_path)

    def on_epoch_end(self, trainer, epoch, train_loss, val_loss, metrics, **kwargs):
        from metrics import monitor_value
        if not _losses_finite(train_loss, val_loss):
            return
        value = float(monitor_value(self.monitor, val_loss, metrics))
        if not (math.isfinite(value) and self.sign * value < self.best_value):
            return
        from checkpoint import atomic_torch_save
        self.best_value = self.sign * value
        self.best_epoch = int(epoch)
        atomic_torch_save(
            {"epoch": epoch, "monitor": self.monitor, "value": value,
             "val_loss": float(val_loss), "model_state_dict": trainer.model.state_dict()},
            self.save_path,
        )
