from __future__ import annotations
import torch
import importlib


class Metric:
    """Base class for metrics.

    ``greater_is_better`` tells monitors (early stopping, checkpoints, best
    weights, HPO objective, pruner) which direction is an improvement.
    """
    name: str = "metric"
    greater_is_better: bool = False

    def __call__(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> float:
        raise NotImplementedError


class MSEMetric(Metric):
    name = "mse"
    def __call__(self, y_pred, y_true):
        return torch.nn.functional.mse_loss(y_pred, y_true).item()


class MAEMetric(Metric):
    name = "mae"
    def __call__(self, y_pred, y_true):
        return torch.nn.functional.l1_loss(y_pred, y_true).item()


class R2Metric(Metric):
    name = "r2"
    greater_is_better = True
    def __call__(self, y_pred, y_true):
        ss_res = ((y_true - y_pred) ** 2).sum()
        ss_tot = ((y_true - y_true.mean()) ** 2).sum()
        if ss_tot == 0:
            return 1.0 if ss_res == 0 else 0.0
        return (1 - ss_res / ss_tot).item()


class AccuracyMetric(Metric):
    """Top-1 accuracy for class logits ``[N, C]`` against integer labels
    ``[N]`` (or one-hot / probability targets ``[N, C]``)."""
    name = "accuracy"
    greater_is_better = True
    def __call__(self, y_pred, y_true):
        pred = y_pred.argmax(dim=-1)
        target = y_true.argmax(dim=-1) if y_true.dim() == y_pred.dim() else y_true
        return (pred == target).float().mean().item()


class MetricRegistry:
    """Registry that holds and computes multiple metrics.

    Metrics are computed once on the concatenated predictions of a whole
    split (not averaged over batches), so non-additive metrics such as R² are
    exact.
    """

    BUILTIN = {
        "mse": MSEMetric,
        "mae": MAEMetric,
        "r2": R2Metric,
        "accuracy": AccuracyMetric,
    }

    def __init__(self, metric_names: list[str] | None = None):
        self.metrics: list[Metric] = []
        if metric_names:
            for name in metric_names:
                if name in self.BUILTIN:
                    self.metrics.append(self.BUILTIN[name]())
                else:
                    # Try importlib path
                    module_name, class_name = name.rsplit(".", 1)
                    module = importlib.import_module(module_name)
                    metric_class = getattr(module, class_name)
                    self.metrics.append(metric_class())

    def compute(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> dict[str, float]:
        results = {}
        for metric in self.metrics:
            results[metric.name] = metric(y_pred, y_true)
        return results

    def monitor_mode(self, monitor: str) -> str:
        """``"min"``/``"max"`` for ``"val_loss"`` or ``"val_<metric name>"``.

        Raises ``ValueError`` when the monitor is not produced by the
        training loop (``val_loss`` or one of this registry's metrics).
        """
        if monitor == "val_loss":
            return "min"
        for metric in self.metrics:
            if monitor == f"val_{metric.name}":
                return "max" if metric.greater_is_better else "min"
        available = ["val_loss"] + [f"val_{m.name}" for m in self.metrics]
        raise ValueError(
            f"monitor '{monitor}' is not produced by the training loop; "
            f"available: {available} (add the metric to `metrics:`)"
        )


def monitor_value(monitor: str, val_loss: float, metrics: dict) -> float:
    """Value of ``monitor`` for one validation pass."""
    return val_loss if monitor == "val_loss" else metrics[monitor]
