import numpy as np
from typing import List, Dict, Tuple, Optional
import bisect
from dataclasses import dataclass, field
from util import predict_final_loss


# ┌──────────────────────────────────────────────────────────┐
#  Trial Dataclass
# └──────────────────────────────────────────────────────────┘
@dataclass
class Trial:
    """Trial class to hold intermediate state."""

    trial_id: int
    current_epoch: int = 0
    seed_values: Dict[int, List[float]] = field(default_factory=dict)

    def add_value(self, seed: int, value: float) -> None:
        """Add a new intermediate value for a given seed."""
        if seed not in self.seed_values:
            self.seed_values[seed] = []
        self.seed_values[seed].append(value)
        self.current_epoch = len(self.seed_values[seed])


# ┌──────────────────────────────────────────────────────────┐
#  Base Pruner Class
# └──────────────────────────────────────────────────────────┘
class BasePruner:
    """
    Pruner base class with Optuna-like interface.
    """

    def __init__(self):
        self._trials: Dict[int, Trial] = {}
        self._current_trial: Optional[Trial] = None

    def register_trial(self, trial_id: int) -> None:
        """Register a new trial."""
        self._trials[trial_id] = Trial(trial_id=trial_id)

    def complete_trial(self, trial_id: int) -> None:
        """Mark a trial as finished and clean up."""
        if trial_id in self._trials:
            if self._current_trial and self._current_trial.trial_id == trial_id:
                self._current_trial = None
            del self._trials[trial_id]

    def discard_trial(self, trial_id: int) -> None:
        """Drop a trial that was pruned or failed without recording it.

        Unlike :meth:`complete_trial`, this never feeds the trial into the
        pruner's statistics, so an early-terminated trial (whose last loss
        is an early-epoch value) cannot distort later pruning decisions.
        """
        if trial_id in self._trials:
            if self._current_trial and self._current_trial.trial_id == trial_id:
                self._current_trial = None
            del self._trials[trial_id]

    # ── Persistence hooks ────────────────────────────────────────────────
    # run() stores ``export_trial()`` in the Optuna trial's user attributes
    # (key ``STORAGE_ATTR``) when a trial completes, and calls
    # ``sync_with_study()`` before each new trial. Pruner state is therefore
    # rebuilt from the study storage: it survives a restarted study and is
    # shared by several worker processes using the same storage.
    STORAGE_ATTR = "pruner_seed_curves"

    def export_trial(self, trial_id: int) -> Optional[Dict[str, List[float]]]:
        """Return the per-seed curves of a trial in a JSON-friendly form."""
        trial = self._trials.get(trial_id)
        if trial is None:
            return None
        return {str(seed): list(values) for seed, values in trial.seed_values.items()}

    def sync_with_study(self, study) -> None:
        """Rebuild pruner statistics from a study's completed trials.

        Default: no-op (stateless pruners). Subclasses with cross-trial
        state override this.
        """

    def report(self, trial_id: int, seed: int, epoch: int, value: float) -> None:
        """Report an intermediate value for a given trial.

        Args:
            trial_id: Trial identifier
            seed: Random seed being used
            epoch: Current epoch number
            value: Intermediate value to report (typically validation loss)
        """
        if trial_id not in self._trials:
            self.register_trial(trial_id)

        trial = self._trials[trial_id]
        trial.add_value(seed, value)
        self._current_trial = trial

    def should_prune(self) -> bool:
        """Decide whether the current trial should be pruned at the current step.

        Returns:
            bool: True if the trial should be pruned
        """
        if not self._current_trial:
            return False
        return self._should_prune_trial(self._current_trial)

    def _should_prune_trial(self, trial: Trial) -> bool:
        """Implementation specific pruning logic."""
        raise NotImplementedError


# ┌──────────────────────────────────────────────────────────┐
#  Predicted Final Loss (PFL) Pruner
# └──────────────────────────────────────────────────────────┘
def _average_ranks(x: np.ndarray) -> np.ndarray:
    """Ranks 0..n-1 with ties sharing their average rank."""
    _, inverse, counts = np.unique(x, return_inverse=True, return_counts=True)
    average = np.cumsum(counts) - (counts - 1) / 2.0 - 1.0
    return average[inverse]


def spearman(a, b) -> float:
    """Spearman rank correlation (NaN when either input is constant)."""
    ra, rb = _average_ranks(np.asarray(a, float)), _average_ranks(np.asarray(b, float))
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


class PFLPruner(BasePruner):
    """Top-k pruner: same-epoch, same-seed comparison gated by a rank check.

    At epoch ``e`` of seed ``s`` of a running trial:

    1. A non-finite latest value prunes immediately.
    2. Nothing is pruned before ``n_startup_trials`` trials have completed or
       before epoch ``n_warmup_epochs``.
    3. **Rank check.** Over the completed trials (at least
       ``min_rank_trials``), the Spearman correlation between the seed-``s``
       value at epoch ``e`` and the seed-``s`` final value must be at least
       ``rank_rho_min``. Below that, the ranking at this epoch does not yet
       predict the final ranking for this problem, and no trial is pruned.
       This replaces a fixed warmup guess: on the validation studies the
       epoch where the ranking settles ranged from 2 to 10+.
    4. **Same-epoch, same-seed comparison.** The trial's mean latest value
       over the seeds it has reported is compared with each top-k trial's
       values at the same epochs of the same seeds; it is pruned when it is
       worse than every top-k trial. Comparing at the same horizon needs no
       extrapolation, and the shared seeds and LR schedule shape cancel.

    The predicted final loss (:func:`util.predict_final_loss`) of each top-k
    trial is kept for reporting (:attr:`top_pairs`), not for the decision:
    on real HPO studies, pruning on extrapolated values cut true top-3 trials
    where the same-epoch comparison did not.
    """

    def __init__(
        self,
        n_startup_trials: int = 10,
        n_warmup_epochs: int = 5,
        top_k: int = 10,
        target_epoch: Optional[int] = None,
        rank_rho_min: float = 0.8,
        min_rank_trials: int = 5,
    ):
        """
        Args:
            target_epoch: Epoch count the reported final loss is predicted at.
                ``None`` (recommended) uses the run config's ``epochs``, set by
                ``run()`` through :meth:`set_max_epochs`.
            rank_rho_min: Minimum Spearman correlation between the value at
                the current epoch and the final value (over completed trials,
                same seed) for pruning to be allowed at that epoch.
            min_rank_trials: Completed trials needed to evaluate the rank
                check; fewer means no pruning.
        """
        super().__init__()
        self.n_startup_trials = n_startup_trials
        self.n_warmup_epochs = n_warmup_epochs
        self.top_k = top_k
        self.target_epoch = target_epoch
        self.rank_rho_min = rank_rho_min
        self.min_rank_trials = min_rank_trials
        self._auto_target_epoch: Optional[int] = None

        # Sorted (final loss, mean PFL, {seed: curve}) of the top-k completed trials.
        self._top: List[Tuple[float, float, Dict[int, List[float]]]] = []
        # {seed: curve} of every completed trial with finite values (rank check).
        self._completed_curves: List[Dict[int, List[float]]] = []
        self.completed_trials = 0

    @property
    def top_pairs(self) -> List[Tuple[float, float]]:
        """(final loss, predicted final loss) of the top-k completed trials."""
        return [(loss, pfl) for loss, pfl, _ in self._top]

    def set_max_epochs(self, epochs: int) -> None:
        """Called by ``run()`` with ``run_config.epochs``. Used as the target
        epoch unless ``target_epoch`` was given explicitly."""
        self._auto_target_epoch = epochs

    @property
    def effective_target_epoch(self) -> int:
        if self.target_epoch is not None:
            return self.target_epoch
        if self._auto_target_epoch is not None:
            return self._auto_target_epoch
        return 50  # legacy default when used outside run()

    def sync_with_study(self, study) -> None:
        """Rebuild the top-k / rank-check state and ``completed_trials`` from
        COMPLETE trials stored in ``study`` (see ``BasePruner.STORAGE_ATTR``)."""
        import optuna
        self._top = []
        self._completed_curves = []
        self.completed_trials = 0
        completed = study.get_trials(
            deepcopy=False, states=(optuna.trial.TrialState.COMPLETE,)
        )
        for frozen in sorted(completed, key=lambda t: t.number):
            curves = frozen.user_attrs.get(self.STORAGE_ATTR)
            if not curves:
                continue
            restored = Trial(trial_id=frozen.number)
            for seed, values in curves.items():
                restored.seed_values[int(seed)] = [float(v) for v in values]
            self.completed_trials += 1
            self._record_completed(restored)

    def complete_trial(self, trial_id: int) -> None:
        """Mark a trial as finished (all seeds ran to the end) and record it.
        Pruned/failed trials must use ``discard_trial``."""
        if trial_id in self._trials:
            self.completed_trials += 1
            self._record_completed(self._trials[trial_id])
            super().complete_trial(trial_id)

    def _record_completed(self, trial: Trial) -> None:
        """Add a completed trial to the rank-check pool and, if good enough,
        to the top k. Non-finite trials enter neither."""
        curves = {s: list(v) for s, v in trial.seed_values.items() if v}
        if not curves or not all(np.all(np.isfinite(v)) for v in curves.values()):
            return
        self._completed_curves.append(curves)
        final_loss, pfl = self._compute_trial_metrics(trial)
        if np.isfinite(final_loss) and self._should_insert_pair(final_loss):
            self._insert_pair(final_loss, pfl, curves)

    def _compute_trial_metrics(self, trial: Trial) -> Tuple[float, float]:
        """Mean last validation loss and mean PFL over the reported seeds."""
        reported = [values for values in trial.seed_values.values() if values]
        if not reported:
            return float("inf"), -float("inf")
        avg_last = sum(values[-1] for values in reported) / len(reported)
        avg_pfl = sum(self._predict_final_loss(v) for v in reported) / len(reported)
        return avg_last, avg_pfl

    def _predict_final_loss(self, losses: List[float]) -> float:
        """Predicted final loss of a curve (reporting only)."""
        if len(losses) < 2:
            return float("inf")
        try:
            return predict_final_loss(losses, self.effective_target_epoch)
        except Exception:
            return float("inf")

    def _should_insert_pair(self, final_loss: float) -> bool:
        """Check if a trial with this final validation loss enters the top k."""
        if len(self._top) < self.top_k:
            return True
        return final_loss < self._top[-1][0]

    def _insert_pair(self, final_loss: float, pfl: float,
                     curves: Optional[Dict[int, List[float]]] = None) -> None:
        """Insert a top-k entry, keeping the list sorted by (loss, pfl)."""
        keys = [(loss, p) for loss, p, _ in self._top]
        idx = bisect.bisect_left(keys, (final_loss, pfl))
        if len(self._top) < self.top_k or idx < self.top_k:
            self._top.insert(idx, (final_loss, pfl, dict(curves or {})))
            del self._top[self.top_k:]

    def rank_reliability(self, seed: int, epoch: int) -> float:
        """Spearman correlation, over completed trials, between the value
        after ``epoch`` epochs and the final value of ``seed`` (NaN when fewer
        than ``min_rank_trials`` completed trials ran past that epoch)."""
        refs = [c[seed] for c in self._completed_curves
                if seed in c and len(c[seed]) > epoch]
        if len(refs) < self.min_rank_trials:
            return float("nan")
        return spearman([c[epoch - 1] for c in refs], [c[-1] for c in refs])

    def _should_prune_trial(self, trial: Trial) -> bool:
        """Implementation of trial pruning logic (see class docstring)."""
        current = {s: v for s, v in trial.seed_values.items() if v}
        if not current or any(not np.isfinite(v[-1]) for v in current.values()):
            return True
        if (
            self.completed_trials < self.n_startup_trials
            or trial.current_epoch <= self.n_warmup_epochs
            or not self._top
        ):
            return False

        seed = next(reversed(current))      # the seed being trained now
        rho = self.rank_reliability(seed, len(current[seed]))
        if not rho >= self.rank_rho_min:    # also False for NaN
            return False

        curr = sum(v[-1] for v in current.values()) / len(current)
        refs = []
        for _, _, curves in self._top:
            same = [curves[s][len(v) - 1] for s, v in current.items()
                    if s in curves and len(curves[s]) >= len(v)]
            if same:
                refs.append(sum(same) / len(same))
        return bool(refs) and curr > max(refs)
