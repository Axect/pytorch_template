from dataclasses import dataclass, asdict, field
import copy
import optuna
import yaml
import importlib
import inspect
import warnings


# ── Duplicate-key-detecting YAML loader ──────────────────────────────────────

class _DuplicateKeyLoader(yaml.SafeLoader):
    pass


def _check_duplicates(loader, node):
    mapping = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node)
        if key in mapping:
            raise yaml.YAMLError(f"Duplicate key '{key}' found in YAML config")
        mapping[key] = loader.construct_object(value_node)
    return mapping


_DuplicateKeyLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _check_duplicates
)


# ── Dataclasses ──────────────────────────────────────────────────────────────

@dataclass
class EarlyStoppingConfig:
    enabled: bool = False
    patience: int = 10
    mode: str = "min"  # "min" or "max"
    min_delta: float = 0.0001


@dataclass
class CheckpointConfig:
    enabled: bool = False
    save_every_n_epochs: int = 10
    keep_last_k: int = 3
    save_best: bool = True
    monitor: str = "val_loss"
    mode: str = "min"


@dataclass
class TrainingConfig:
    """Training-loop options. Every default reproduces the original loop."""
    grad_clip_norm: float | None = None   # clip total grad L2 norm (None = off)
    grad_accum_steps: int = 1             # micro-batches per optimizer step
    amp: str = "none"                     # "none" | "bf16" | "fp16" (autocast)
    exclude_bias_norm_from_weight_decay: bool = False  # ndim<2 params -> wd 0
    compile: bool = False                 # model.compile() (torch.compile)
    num_workers: int = 0                  # DataLoader workers
    pin_memory: bool | None = None        # None = auto (True on CUDA)
    deterministic: bool = False           # torch.use_deterministic_algorithms
    fast_tensor_loader: bool = True       # batched indexing for TensorDataset
    restore_best_weights: bool = False    # model.pt = lowest-val_loss epoch

    # Fields that do not change the optimization trajectory (speed and
    # reproducibility mechanics, which weights model.pt holds); excluded from
    # the resume config hash.
    HASH_EXEMPT = ("compile", "num_workers", "pin_memory", "deterministic",
                   "fast_tensor_loader", "restore_best_weights")


@dataclass
class RunConfig:
    project: str
    device: str
    seeds: list[int]
    net: str
    optimizer: str
    scheduler: str
    epochs: int
    batch_size: int
    net_config: dict[str, int]
    optimizer_config: dict[str, int | float]
    scheduler_config: dict[str, int | float]
    early_stopping_config: EarlyStoppingConfig = field(
        default_factory=lambda: EarlyStoppingConfig()
    )
    criterion: str = "torch.nn.MSELoss"
    criterion_config: dict = field(default_factory=dict)
    data: str = "util.load_data"
    checkpoint_config: CheckpointConfig = field(
        default_factory=lambda: CheckpointConfig()
    )
    monitor: str = "val_loss"
    wandb: bool = True
    training_config: TrainingConfig = field(
        default_factory=lambda: TrainingConfig()
    )
    # Validation metrics logged every epoch next to val_loss (metrics.csv,
    # W&B): built-in names ("mse", "mae", "r2", "accuracy") or dotted paths
    # to a ``metrics.Metric`` subclass. Logging only; not part of the hash.
    metrics: list[str] = field(default_factory=list)

    def __post_init__(self):
        # ── Convert dicts to dataclass instances ──
        if isinstance(self.early_stopping_config, dict):
            self.early_stopping_config = EarlyStoppingConfig(
                **self.early_stopping_config
            )
        if isinstance(self.checkpoint_config, dict):
            self.checkpoint_config = CheckpointConfig(
                **self.checkpoint_config
            )
        if isinstance(self.training_config, dict):
            self.training_config = TrainingConfig(**self.training_config)

        # ── Tier 1: Structural validation ──
        if self.epochs <= 0:
            raise ValueError(f"epochs must be > 0, got {self.epochs}")
        if self.batch_size <= 0:
            raise ValueError(f"batch_size must be > 0, got {self.batch_size}")
        if not self.seeds:
            raise ValueError("seeds must be non-empty")

        for name, path in [("net", self.net), ("optimizer", self.optimizer),
                           ("scheduler", self.scheduler)]:
            if "." not in path:
                raise ValueError(
                    f"{name} must be in module.Class format (contain at least one '.'), "
                    f"got '{path}'"
                )

        if self.data and "." not in self.data:
            raise ValueError(
                f"data must be in module.function format (contain at least one '.'), "
                f"got '{self.data}'"
            )

        if not isinstance(self.wandb, bool):
            raise ValueError(
                f"wandb must be a boolean, got {type(self.wandb).__name__}"
            )

        if self.early_stopping_config.enabled:
            if self.early_stopping_config.patience <= 0:
                raise ValueError(
                    f"early_stopping patience must be > 0, got "
                    f"{self.early_stopping_config.patience}"
                )
            if self.early_stopping_config.mode not in ("min", "max"):
                raise ValueError(
                    f"early_stopping mode must be 'min' or 'max', got "
                    f"'{self.early_stopping_config.mode}'"
                )

        if self.checkpoint_config.mode not in ("min", "max"):
            raise ValueError(
                f"checkpoint_config mode must be 'min' or 'max', got "
                f"'{self.checkpoint_config.mode}'"
            )

        tc = self.training_config
        if tc.grad_clip_norm is not None and tc.grad_clip_norm <= 0:
            raise ValueError(f"grad_clip_norm must be > 0 or null, got {tc.grad_clip_norm}")
        if not isinstance(tc.grad_accum_steps, int) or tc.grad_accum_steps < 1:
            raise ValueError(f"grad_accum_steps must be an int >= 1, got {tc.grad_accum_steps}")
        if tc.amp not in ("none", "bf16", "fp16"):
            raise ValueError(f"amp must be 'none', 'bf16' or 'fp16', got '{tc.amp}'")
        if tc.num_workers < 0:
            raise ValueError(f"num_workers must be >= 0, got {tc.num_workers}")
        from metrics import MetricRegistry
        if not isinstance(self.metrics, list):
            raise ValueError(f"metrics must be a list, got {type(self.metrics).__name__}")
        for name in self.metrics:
            if name not in MetricRegistry.BUILTIN and "." not in str(name):
                raise ValueError(
                    f"unknown metric '{name}': use one of "
                    f"{sorted(MetricRegistry.BUILTIN)} or a module.Class path"
                )

        # Monitors: val_loss or val_<name> of a configured metric, with a mode
        # that matches the metric's direction (r2/accuracy: max).
        def _mode(monitor):
            if monitor == "val_loss":
                return "min"
            return MetricRegistry(self.metrics).monitor_mode(monitor)
        monitor_mode = _mode(self.monitor)
        if (self.early_stopping_config.enabled
                and self.early_stopping_config.mode != monitor_mode):
            raise ValueError(
                f"early_stopping mode '{self.early_stopping_config.mode}' contradicts "
                f"monitor '{self.monitor}' (improves when {monitor_mode})"
            )
        ckpt_mode = _mode(self.checkpoint_config.monitor)
        if self.checkpoint_config.mode != ckpt_mode:
            raise ValueError(
                f"checkpoint_config mode '{self.checkpoint_config.mode}' contradicts "
                f"monitor '{self.checkpoint_config.monitor}' (improves when {ckpt_mode})"
            )

        # ── Freeze the config ──
        object.__setattr__(self, '_frozen', True)

    @property
    def monitor_mode(self) -> str:
        """``"min"``/``"max"`` direction of :attr:`monitor`."""
        if self.monitor == "val_loss":
            return "min"
        from metrics import MetricRegistry
        return MetricRegistry(self.metrics).monitor_mode(self.monitor)

    def __setattr__(self, name, value):
        if name == '_frozen' or not getattr(self, '_frozen', False):
            object.__setattr__(self, name, value)
        else:
            raise AttributeError(
                "RunConfig is frozen. Use with_overrides() to create a modified copy."
            )

    def validate_for_execution(self):
        """Tier 2 — runtime validation: check device & importlib paths."""
        # ── Device availability ──
        if self.device.startswith("cuda"):
            import torch
            if not torch.cuda.is_available():
                raise RuntimeError(
                    f"Device '{self.device}' requested but CUDA is not available"
                )

        # ── Import path resolution ──
        for label, dotted_path in [
            ("net", self.net),
            ("optimizer", self.optimizer),
            ("scheduler", self.scheduler),
            ("criterion", self.criterion),
            ("data", self.data),
        ]:
            module_name, class_name = dotted_path.rsplit(".", 1)
            try:
                module = importlib.import_module(module_name)
            except ImportError as e:
                raise ImportError(
                    f"Cannot import module '{module_name}' for {label}: {e}"
                ) from e
            if not hasattr(module, class_name):
                raise AttributeError(
                    f"Module '{module_name}' has no attribute '{class_name}' "
                    f"(for {label})"
                )

    def validate_semantics(self) -> list[str]:
        """Tier 3 — semantic validation: check logical relationships between config values.

        Returns list of warning strings. Empty list means all checks passed.
        """
        issues = []

        # Check optimizer lr is positive
        lr = self.optimizer_config.get("lr")
        if lr is not None and lr <= 0:
            issues.append(f"optimizer_config.lr must be positive, got {lr}")

        # Check seeds are unique
        if len(self.seeds) != len(set(self.seeds)):
            issues.append(f"seeds contains duplicates: {self.seeds}")

        # Scheduler-specific checks
        scheduler_class = self.scheduler.rsplit(".", 1)[-1]

        if scheduler_class in ("ExpHyperbolicLRScheduler", "HyperbolicLRScheduler"):
            total_steps = self.scheduler_config.get("total_steps")
            upper_bound = self.scheduler_config.get("upper_bound")
            if total_steps is not None and total_steps != self.epochs:
                # The scheduler is stepped once per epoch, so total_steps is
                # the number of epochs the LR curve is laid out over.
                issues.append(
                    f"scheduler total_steps ({total_steps}) != epochs ({self.epochs}) "
                    f"for {scheduler_class} (scheduler steps once per epoch)"
                )
            if total_steps is not None and upper_bound is not None:
                if upper_bound < total_steps:
                    issues.append(
                        f"scheduler upper_bound ({upper_bound}) must be >= "
                        f"total_steps ({total_steps}) for {scheduler_class}"
                    )

        if scheduler_class == "CosineAnnealingLR":
            t_max = self.scheduler_config.get("T_max")
            if t_max is not None and t_max != self.epochs:
                issues.append(
                    f"CosineAnnealingLR T_max ({t_max}) != epochs ({self.epochs})"
                )

        # Check early stopping patience vs epochs
        if self.early_stopping_config.enabled:
            if self.early_stopping_config.patience >= self.epochs:
                issues.append(
                    f"early_stopping patience ({self.early_stopping_config.patience}) >= "
                    f"epochs ({self.epochs}) — early stopping will never trigger"
                )

        return issues

    def with_overrides(self, **kwargs) -> 'RunConfig':
        """Return a new RunConfig with the given fields replaced (deep-merge dicts)."""
        current = copy.deepcopy(asdict(self))
        for key, value in kwargs.items():
            if isinstance(value, dict) and isinstance(current.get(key), dict):
                current[key] = {**current[key], **value}
            else:
                current[key] = value
        current.pop('_frozen', None)
        return RunConfig(**current)

    @classmethod
    def from_yaml(cls, path: str):
        with open(path, "r") as file:
            config = yaml.load(file, Loader=_DuplicateKeyLoader)
        return cls(**config)

    def to_yaml(self, path: str):
        with open(path, "w") as file:
            yaml.dump(asdict(self), file, sort_keys=False)

    def create_model(self):
        module_name, class_name = self.net.rsplit(".", 1)
        module = importlib.import_module(module_name)
        model_class = getattr(module, class_name)
        return model_class(self.net_config, device=self.device)

    def create_optimizer(self, model):
        module_name, class_name = self.optimizer.rsplit(".", 1)
        module = importlib.import_module(module_name)
        optimizer_class = getattr(module, class_name)
        params = model.parameters()
        if self.training_config.exclude_bias_norm_from_weight_decay:
            # Biases and norm-layer scales (ndim < 2) get no weight decay.
            # Split regardless of optimizer_config: optimizers such as AdamW
            # apply a non-zero weight_decay by default. The decay group keeps
            # the optimizer's own (configured or default) weight_decay.
            decay, no_decay = [], []
            for p in model.parameters():
                if p.requires_grad:
                    (decay if p.ndim >= 2 else no_decay).append(p)
            params = [{"params": decay}] if decay else []
            if no_decay:
                params.append({"params": no_decay, "weight_decay": 0.0})
        return optimizer_class(params, **self.optimizer_config)

    def create_scheduler(self, optimizer):
        scheduler_module, scheduler_class = self.scheduler.rsplit(".", 1)
        scheduler_module = importlib.import_module(scheduler_module)
        scheduler_class = getattr(scheduler_module, scheduler_class)
        return scheduler_class(optimizer, **self.scheduler_config)

    def create_criterion(self):
        module_name, class_name = self.criterion.rsplit(".", 1)
        module = importlib.import_module(module_name)
        criterion_class = getattr(module, class_name)
        return criterion_class(**self.criterion_config)

    def load_data(self):
        """Load data using the configured data module path."""
        module_name, func_name = self.data.rsplit(".", 1)
        module = importlib.import_module(module_name)
        load_fn = getattr(module, func_name)
        return load_fn()

    def load_splits(self):
        """``(train, val, test)`` from the data function; ``test`` is ``None``
        when the function returns only ``(train, val)``.

        The test split is for the final, one-time evaluation of a selected
        model (``cli evaluate --split test``, ``cli hpo-finalize``); training,
        early stopping, checkpoints, pruning and HPO only see train/val.
        """
        splits = tuple(self.load_data())
        if len(splits) == 2:
            return splits[0], splits[1], None
        if len(splits) == 3:
            return splits
        raise ValueError(
            f"data function '{self.data}' must return (train, val) or "
            f"(train, val, test), got {len(splits)} items"
        )

    def gen_group_name(self):
        name = f"{self.net.split('.')[-1]}"
        for k, v in self.net_config.items():
            name += f"_{k[0]}_{v}"
        name += f"_{abbreviate(self.optimizer.split('.')[-1])}"
        for k, v in self.optimizer_config.items():
            name += f"_{k[0]}_{v:.4e}" if isinstance(v, float) else f"_{k[0]}_{v}"
        name += f"_{abbreviate(self.scheduler.split('.')[-1])}"
        for k, v in self.scheduler_config.items():
            name += f"_{k[0]}_{v:.4e}" if isinstance(v, float) else f"_{k[0]}_{v}"
        # Result-affecting training options get a suffix only when they differ
        # from the defaults, so existing group names are unchanged but a run
        # with e.g. amp/clipping is not mistaken for an already-completed one.
        tc, default_tc = self.training_config, TrainingConfig()
        abbrev = {"grad_clip_norm": "gc", "grad_accum_steps": "ga", "amp": "amp",
                  "exclude_bias_norm_from_weight_decay": "nwd"}
        for k, short in abbrev.items():
            v = getattr(tc, k)
            if v != getattr(default_tc, k):
                name += f"_{short}_{v:.4e}" if isinstance(v, float) else f"_{short}_{v}"
        return name

    def gen_tags(self):
        return [
            self.net.split(".")[-1],
            *[f"{k[0]}={v}" for k, v in self.net_config.items()],
            self.optimizer.split(".")[-1],
            self.scheduler.split(".")[-1],
        ]

    def gen_config(self):
        return asdict(self)


def default_run_config():
    return RunConfig(
        project="PyTorch_Template",
        device="cpu",
        seeds=[42],
        net="model.MLP",
        optimizer="torch.optim.adamw.AdamW",
        scheduler="torch.optim.lr_scheduler.CosineAnnealingLR",
        epochs=50,
        batch_size=256,
        net_config={
            "nodes": 128,
            "layers": 4,
        },
        optimizer_config={
            "lr": 1e-3,
        },
        scheduler_config={
            "T_max": 50,
            "eta_min": 1e-5,
        },
    )


class TrialSeededSampler(optuna.samplers.BaseSampler):
    """Runs a fresh copy of the configured sampler for every trial, seeded
    with ``base_seed + trial.number``.

    Optuna's TPE, random and grid samplers keep their history in the study
    storage and only their random number generator in memory, so a
    per-trial copy samples like a long-lived one except that its randomness
    is tied to the trial number instead of to the process. Trial numbers are
    assigned atomically by the storage, therefore:

    * the same seed reproduces the same proposals for a new study;
    * a restarted study continues with new seeds instead of replaying the
      proposals of its first run;
    * parallel workers sharing one storage never draw identical random
      proposals (a single seeded sampler per worker would give every worker
      started on the same study the same sequence).
    """

    def __init__(self, factory, base_seed: int):
        self._factory = factory
        self._base_seed = base_seed
        self._samplers = {}  # trial number -> sampler for that trial

    def _for(self, trial):
        sampler = self._samplers.get(trial.number)
        if sampler is None:
            sampler = self._samplers[trial.number] = self._factory(self._base_seed + trial.number)
        return sampler

    def before_trial(self, study, trial):
        self._for(trial).before_trial(study, trial)

    def infer_relative_search_space(self, study, trial):
        return self._for(trial).infer_relative_search_space(study, trial)

    def sample_relative(self, study, trial, search_space):
        return self._for(trial).sample_relative(study, trial, search_space)

    def sample_independent(self, study, trial, param_name, param_distribution):
        return self._for(trial).sample_independent(study, trial, param_name, param_distribution)

    def after_trial(self, study, trial, state, values):
        self._for(trial).after_trial(study, trial, state, values)
        self._samplers.pop(trial.number, None)

    def reseed_rng(self):
        pass  # seeds are per trial; nothing process-wide to reseed


@dataclass
class OptimizeConfig:
    study_name: str
    trials: int
    seed: int
    metric: str
    direction: str
    sampler: dict = field(default_factory=dict)
    pruner: dict = field(default_factory=dict)
    search_space: dict = field(default_factory=dict)
    # Per-seed value the study optimizes: "final" (last epoch, default) or
    # "best" (best value of `metric` over epochs; pairs with early stopping).
    objective: str = "final"
    # How per-seed values combine into the trial value: "mean" (default),
    # "mean_std" (mean plus one std in the worse direction: penalizes
    # seed-fragile configs), or "worst" (worst seed).
    seed_aggregate: str = "mean"

    SEED_AGGREGATES = ("mean", "mean_std", "worst")

    def __post_init__(self):
        # `metric` is val_loss or val_<name> of a run-config metric; it is
        # checked against the run config (and its direction) in run().
        if not (self.metric == "val_loss" or str(self.metric).startswith("val_")):
            raise ValueError(
                f"metric must be 'val_loss' or 'val_<metric name>', got '{self.metric}'"
            )
        if self.direction not in ("minimize", "maximize"):
            raise ValueError(
                f"direction must be 'minimize' or 'maximize', got '{self.direction}'"
            )
        if self.objective not in ("final", "best"):
            raise ValueError(
                f"objective must be 'final' or 'best', got '{self.objective}'"
            )
        if self.seed_aggregate not in self.SEED_AGGREGATES:
            raise ValueError(
                f"seed_aggregate must be one of {self.SEED_AGGREGATES}, "
                f"got '{self.seed_aggregate}'"
            )

    @classmethod
    def from_yaml(cls, path):
        with open(path, "r") as file:
            config = yaml.load(file, Loader=_DuplicateKeyLoader)
        return cls(**config)

    def to_yaml(self, path):
        with open(path, "w") as file:
            yaml.dump(asdict(self), file, sort_keys=False)

    def _create_sampler(self):
        module_name, class_name = self.sampler["name"].rsplit(".", 1)
        module = importlib.import_module(module_name)
        sampler_class = getattr(module, class_name)
        # Copy so we never mutate the loaded config dict.
        sampler_kwargs = dict(self.sampler.get("kwargs") or {})
        if class_name == "GridSampler":
            sampler_kwargs["search_space"] = self.grid_search_space()
        try:
            accepts_seed = "seed" in inspect.signature(sampler_class).parameters
        except (TypeError, ValueError):
            accepts_seed = False

        def build(seed=None):
            kwargs = dict(sampler_kwargs)
            if seed is not None:
                kwargs["seed"] = seed
            # TPE's multivariate / group / constant_liar are flagged
            # experimental by Optuna but are the recommended settings.
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=optuna.exceptions.ExperimentalWarning)
                return sampler_class(**kwargs)

        if not accepts_seed:
            return build()
        # Seed = top-level `seed` (or sampler.kwargs.seed) + trial number:
        # reproducible, a restarted study does not replay earlier proposals,
        # and parallel workers sharing the storage (unique trial numbers)
        # never draw the same random proposals.
        return TrialSeededSampler(build, int(sampler_kwargs.pop("seed", self.seed)))

    def create_pruner(self):
        if not self.pruner:
            return None
        module_name, class_name = self.pruner["name"].rsplit(".", 1)
        module = importlib.import_module(module_name)
        pruner_class = getattr(module, class_name)
        pruner_kwargs = self.pruner.get("kwargs", {})
        return pruner_class(**pruner_kwargs)

    def create_study(self, project, pruner=None):
        """Create (or load) the study.

        A native Optuna pruner (``optuna.pruners.*``) is attached to the study
        so ``trial.should_prune()`` works; template pruners (``PFLPruner``)
        are driven by ``run()`` instead and are not passed to Optuna.
        """
        storage = f"sqlite:///{project}.db"
        sampler = self._create_sampler()
        study = {
            "study_name": self.study_name,
            "storage": storage,
            "sampler": sampler,
            "direction": self.direction,
            "load_if_exists": True,
        }
        if isinstance(pruner, optuna.pruners.BasePruner):
            study["pruner"] = pruner
        else:
            # Template pruners decide themselves; keep Optuna from pruning.
            study["pruner"] = optuna.pruners.NopPruner()
        return optuna.create_study(**study)

    def suggest_params(self, trial):
        params = {}
        for category, config in self.search_space.items():
            params[category] = {}
            for param, param_config in config.items():
                if param_config["type"] == "int":
                    params[category][param] = trial.suggest_int(
                        f"{category}_{param}",
                        param_config["min"],
                        param_config["max"],
                        step=param_config.get("step", 1),
                    )
                elif param_config["type"] == "float":
                    if param_config.get("log", False):
                        params[category][param] = trial.suggest_float(
                            f"{category}_{param}",
                            param_config["min"],
                            param_config["max"],
                            log=True,
                        )
                    else:
                        params[category][param] = trial.suggest_float(
                            f"{category}_{param}",
                            param_config["min"],
                            param_config["max"],
                        )
                elif param_config["type"] == "categorical":
                    params[category][param] = trial.suggest_categorical(
                        f"{category}_{param}", param_config["choices"]
                    )
        return params

    def trial_run_config(self, base_config: "RunConfig", params: dict,
                         project: str) -> "RunConfig":
        """RunConfig of one HPO trial: ``params`` (from :meth:`suggest_params`,
        ``{category: {name: value}}``) deep-merged into ``base_config``."""
        overrides = {"project": project}
        overrides.update(params)
        return base_config.with_overrides(**overrides)

    def params_of(self, frozen_trial) -> dict:
        """Rebuild the :meth:`suggest_params` dict of a finished trial."""
        return self.suggest_params(optuna.trial.FixedTrial(frozen_trial.params))

    def run_kwargs(self) -> dict:
        """Objective arguments for ``util.run`` (what one trial returns)."""
        return {"objective": self.objective, "metric": self.metric,
                "direction": self.direction, "seed_aggregate": self.seed_aggregate}

    def grid_search_space(self):
        params = {}
        for category, config in self.search_space.items():
            for param, param_config in config.items():
                if param_config["type"] == "categorical":
                    params[f"{category}_{param}"] = param_config["choices"]
                else:
                    raise ValueError(
                        f"Unsupported grid search space type: {param_config['type']}"
                    )
        return params


def abbreviate(s: str):
    return "".join([w for w in s if w.isupper()])
