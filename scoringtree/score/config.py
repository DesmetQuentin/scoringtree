import logging
from typing import TypeVar, Dict, Callable, Any
import yaml
import numpy as np

from .metric import Metric

log = logging.getLogger(__name__)

T = TypeVar("T")


def _check_config_validity(config: Dict[str, Any] = {}) -> None:
    # Parameter-wise checking
    for key, value in config.items():
        if key == "profile":
            if value not in {"exponential", "cubic", "linear"}:
                raise ValueError(
                    f"Provided `{key}` ({value}) not in {tuple(['exponential', 'cubic', 'linear'])}."
                )

        elif key == "cubic_steepness":
            if value < 0 or value > 100:
                raise ValueError(
                    f"Provided `{key}` ({value}) out of range (must range between 0 and 100)."
                )

        elif key == "tolerance_parameter":
            if value < 0 or value >= 1:
                raise ValueError(
                    f"Provided `{key}` ({value}) out of range (must range between 0 and 1, excluding 1)."
                )

        elif key == "exp_beta_bounds":
            if len(value) != 2:
                raise ValueError(
                    f"Provided `{key}` ({value}) is not a pair."
                )
            if value[1] <= value[0]:
                raise ValueError(
                    f"Provided `{key}` ({value}) inconsistent (lower bound is needed first)."
                )
            if value[0] < 1 or value[1] < 1:
                raise ValueError(
                    f"Provided `{key}` ({value}) out of range (bounds must be greater than 1)."
                )

        elif key == "exp_beta_increments":
            if len(value) == 0:
                raise ValueError(
                    f"Provided `{key}` ({value}) is empty."
                )
            if len(value) > 1 and not all(
                value[i] < value[i - 1] for i in range(1, len(value))
            ):
                raise ValueError(
                    f"Provided `{key}` ({value}) inconsistent (must be in decreasing order)."
                )
            if any(v < 0 for v in value):
                raise ValueError(
                    f"Provided `{key}` ({value}) out of range (must be strictly positive)."
                )

        elif key in {"exp_metric_target", "exp_tuning_metric"}:
            try:
                eval(value)
            except:
                log.error(f"{value} for `{key}` does not have correct syntax.")
                raise ValueError(
                    f"Provided `{key}` ({value}) inconsistent. See `logging` errors."
                )


class ScoreConfig:
    def __init__(self):
        self.config: Dict[str, Any] = {
            "profile": "cubic",
            "tolerance_parameter": 0,
            "cubic_steepness": 50,
            "exp_beta_bounds": (1, 30),
            "exp_beta_increments": [1, 0.1, 0.01],
            "exp_tuning_metric": lambda score: np.std(score),
            "exp_metric_target": lambda metric: max(metric),
        }

        self.metrics: Dict[str, Metric] = {
            "NSD": Metric(
                name="NSD",
                bounds=(0, None),
                transform=lambda x: -abs(x - 1),
            ),
            "CC": Metric(
                name="CC",
                bounds=(-1, 1),
                transform=lambda x: x - 1,
            ),
            "MB": Metric(
                name="MB",
                bounds=(None, None),
                transform=lambda x: -abs(x),
            ),
        }

        self._cubic_scoring: Callable[[float], float]
        self._linear_scoring: Callable[[float], float]
        self._tuning_metric: Callable[[float], float]
        self._metric_target: Callable[[float], float]

        self._is_ready: bool = False

    @property
    def is_ready(self) -> bool:
        return self._is_ready

    def set_ready(self) -> None:
        # Maybe some checks?
        self._is_ready = True

    def _check_compatibility(self) -> None:
        # Compatibility checking
        if self.config["exp_beta_increments"][0] > (
            self.config["exp_beta_bounds"][1] - self.config["exp_beta_bounds"][0]
        ):
            log.error(
                f"Provided `exp_beta_increments` ({self.config['exp_beta_increments']})"
            )
            log.error(
                f"and `exp_beta_bounds` ({self.config['exp_beta_bounds']}) are incompatible"
            )
            log.error("(first increment must be greater than the range)")
            raise ValueError(
                "Incompatible `exp_beta_increments` and `exp_beta_bounds`. See `logging` errors."
            )

    def update_from_dict(
        self,
        config: Dict[str, Any] = {},
        metrics: Dict[str, Any] = {},
        check_compatibility: bool = True,
    ) -> None:
        _check_config_validity(config)
        self.config.update(config)

        if check_compatibility:
            self._check_compatibility()

        if metrics != {} and not isinstance(list(metrics.values())[0], Metric):
            self.metrics.update(
                {
                    name: (
                        Metric(name=name, **metric)
                        if "name" not in metric.keys()
                        else Metric(**metric)
                    )
                    for name, metric in metrics.items()
                }
            )
        else:
            self.metrics.update(metrics)

    def update_from_yaml(
        self, yaml_file: str, check_compatibility: bool = True
    ) -> None:
        with open(yaml_file, "r") as file:
            data = yaml.safe_load(file)
            config = data.get("config", {})
            metrics = data.get("metrics", {})
        self.update_from_dict(
            config=config, metrics=metrics, check_compatibility=check_compatibility
        )

    def _configure_exponential_scoring(self) -> None:

        self._tuning_metric = eval(self.config['exp_tuning_metric'])
        self._metric_target = eval(self.config['exp_metric_target'])

    def _configure_cubic_scoring(self) -> None:

        # Actual steepness ranges between -50 and 100
        steepness: float = 1.5 * self.config["cubic_steepness"] - 50
        # Central x
        xc: float = -1

        # Set up the profile
        d: float = 0.5
        c: float = (1 - steepness / 100) * 0.5 / (-xc)
        b: float = 0
        a: float = (d + xc * c) / (-xc) ** 3

        def cubic_scoring(x: float) -> float:
            return (
                a * (x - xc) ** 3 + b * (x - xc) ** 2 + c * (x - xc) + d
                if x > xc
                else 0
            )

        self._cubic_scoring = cubic_scoring

    def _configure_linear_scoring(self) -> None:

        # Central x
        xc: float = -1

        # Set up the profile
        b: float = 0.5
        a: float = 0.5 / (-xc)

        def linear_scoring(x: float) -> float:
            return a * (x - xc) + b if x > xc else 0

        self._linear_scoring = linear_scoring

    def configure_scoring_profiles(self) -> None:
        if self.config["profile"] == "exponential":
            self._configure_exponential_scoring()
        elif self.config["profile"] == "cubic":
            self._configure_cubic_scoring()
        elif self.config["profile"] == "linear":
            self._configure_linear_scoring()
