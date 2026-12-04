from typing import Any, Callable, Dict, Optional, Sequence

import numpy as np
import yaml

from .expression import compile_expression
from .metric import Metric


def _check_config_validity(config: Dict[str, Any]) -> None:
    """Validates the configuration parameters for scoring.

    This function performs comprehensive checks on a dictionary of
    configuration parameters to ensure their validity for use in scoring
    calculations.

    Args:
        config (Dict[str, Any]): A dictionary containing the configuration parameters.

    Raises:
        ValueError: If any of the following conditions are met:
            - The 'profile' parameter is not one of "exponential", "cubic", or "linear".
            - The 'cubic_steepness' parameter is not between 0 and 100 (inclusive).
            - The 'tolerance_parameter' parameter is not between 0 and 1 (exclusive for 1).
            - The 'exp_beta_bounds' parameter is not a pair of values or the lower bound is not strictly less than the upper bound.
            - The 'exp_beta_increments' parameter is an empty list, contains negative values, or is not in decreasing order.
            - The 'exp_metric_target' or 'exp_tuning_metric' parameters are strings rejected by 'compile_expression'.
    """
    for key, value in config.items():
        if key == "profile":
            if value not in {"exponential", "cubic", "linear"}:
                raise ValueError(
                    f"Provided '{key}' ({value}) not in {tuple(['exponential', 'cubic', 'linear'])}."
                )

        elif key == "cubic_steepness":
            if value < 0 or value > 100:
                raise ValueError(
                    f"Provided '{key}' ({value}) out of range (must range between 0 and 100)."
                )

        elif key == "tolerance_parameter":
            if value < 0 or value >= 1:
                raise ValueError(
                    f"Provided '{key}' ({value}) out of range (must range between 0 and 1, excluding 1)."
                )

        elif key == "exp_beta_bounds":
            if len(value) != 2:
                raise ValueError(f"Provided '{key}' ({value}) is not a pair.")
            if value[1] <= value[0]:
                raise ValueError(
                    f"Provided '{key}' ({value}) inconsistent (lower bound is needed first)."
                )
            if value[0] < 1 or value[1] < 1:
                raise ValueError(
                    f"Provided '{key}' ({value}) out of range (bounds must be greater than 1)."
                )

        elif key == "exp_beta_increments":
            if len(value) == 0:
                raise ValueError(f"Provided '{key}' ({value}) is empty.")
            if len(value) > 1 and not all(
                value[i] < value[i - 1] for i in range(1, len(value))
            ):
                raise ValueError(
                    f"Provided '{key}' ({value}) inconsistent (must be in decreasing order)."
                )
            if any(v < 0 for v in value):
                raise ValueError(
                    f"Provided '{key}' ({value}) out of range (must be strictly positive)."
                )

        elif key in {"exp_metric_target", "exp_tuning_metric"}:
            if isinstance(value, str):
                try:
                    compile_expression(value)
                except ValueError as e:
                    raise ValueError(
                        f"Provided '{key}' ({value}) is rejected: {e}."
                    ) from e
            elif not callable(value):
                raise TypeError(
                    f"Invalid type for provided '{key}' ({value}) (must be a lambda string or a callable function)."
                )


class _ScoreConfig:
    """Manages configuration and metrics for scoring."""

    def __init__(self) -> None:
        """Initializes a ScoreConfig object.

        Class attributes:
            config (Dict[str, Any]): Configuration parameters for scoring profiles.
            metrics (Dict[str, Metric]): Collection of metrics for evaluation.
            _cubic_scoring (Callable[[float], float]): Cubic scoring function (initialized after configuration).
            _linear_scoring (Callable[[float], float]): Linear scoring function (initialized after configuration).
            _tuning_metric (Callable[[Sequence[float]], float]): Tuning metric function for exponential profile (initialized after configuration).
            _metric_target (Callable[[Sequence[float]], float]): Target function for exponential profile (initialized after configuration).
            _is_ready (bool): Flag indicating if the configuration is ready for use.
        """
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
        self._tuning_metric: Callable[[Sequence[float]], float]
        self._metric_target: Callable[[Sequence[float]], float]

        self._is_ready: bool = False

    def reset(self) -> None:
        self.__init__()  # type: ignore[misc]

    @property
    def is_ready(self) -> bool:
        """Indicates whether the ScoreConfig is fully configured and ready for use."""
        return self._is_ready

    def set_ready(self) -> None:
        """Sets the ScoreConfig as ready."""
        # Maybe some checks?
        self._is_ready = True

    def _check_compatibility(self) -> None:
        """Verifies compatibility between 'exp_beta_increments' and 'exp_beta_bounds'.

        Raises:
            ValueError: If the parameters are incompatible (first increment larger than the range).
        """
        if self.config["exp_beta_increments"][0] > (
            self.config["exp_beta_bounds"][1] - self.config["exp_beta_bounds"][0]
        ):
            raise ValueError(
                "Incompatible 'exp_beta_increments' "
                f"({self.config['exp_beta_increments']}) and 'exp_beta_bounds' "
                f"({self.config['exp_beta_bounds']}): the first increment must be "
                "smaller than the range."
            )

    def update_from_dict(
        self,
        config: Optional[Dict[str, Any]] = None,
        metrics: Optional[Dict[str, Any]] = None,
        check_compatibility: bool = True,
    ) -> None:
        """Updates the configuration and metrics from a dictionary.

        Args:
            config (Dict[str, Any]): Configuration parameters to update.
            metrics (Dict[str, Any]): Metric definitions to update.
            check_compatibility (bool): Whether to check compatibility between 'exp_beta_increments' and 'exp_beta_bounds'.
        """
        config = config or {}
        metrics = metrics or {}
        _check_config_validity(config)
        self.config.update(config)

        if check_compatibility:
            self._check_compatibility()

        if metrics and not isinstance(list(metrics.values())[0], Metric):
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
        """Updates the configuration and metrics from a YAML file.

        Args:
            yaml_file (str): Path to the YAML configuration file.
            check_compatibility (bool): Whether to check compatibility between 'exp_beta_increments' and 'exp_beta_bounds'.
        """
        with open(yaml_file, "r") as file:
            data = yaml.safe_load(file)
            config = data.get("config", {})
            metrics = data.get("metrics", {})
        self.update_from_dict(
            config=config, metrics=metrics, check_compatibility=check_compatibility
        )

    def _configure_exponential_scoring(self) -> None:
        """Configures the exponential scoring profile.

        This method evaluates the 'exp_tuning_metric' and 'exp_metric_target'
        expressions from the configuration and sets the corresponding
        attributes for exponential scoring.
        """
        if isinstance(self.config["exp_tuning_metric"], str):
            self._tuning_metric = compile_expression(self.config["exp_tuning_metric"])
        else:
            self._tuning_metric = self.config["exp_tuning_metric"]
        if isinstance(self.config["exp_metric_target"], str):
            self._metric_target = compile_expression(self.config["exp_metric_target"])
        else:
            self._metric_target = self.config["exp_metric_target"]

    def _configure_cubic_scoring(self) -> None:
        """Configures the cubic scoring profile.

        This method calculates the coefficients for the cubic scoring function
        based on the configured 'cubic_steepness' and sets the
        '_cubic_scoring' attribute to the resulting function.
        """
        # Actual steepness ranges between -50 and 100
        steepness: float = 1.5 * self.config["cubic_steepness"] - 50
        # Central x
        xc: float = -1

        # Sets up the profile
        d: float = 0.5
        c: float = (1 - steepness / 100) * 0.5 / (-xc)
        b: float = 0
        a: float = (d + xc * c) / (-xc) ** 3

        def cubic_scoring(x: float) -> float:
            return (
                a * (x - xc) ** 3 + b * (x - xc) ** 2 + c * (x - xc) + d
                if (x - xc) > xc
                else 0
            )

        self._cubic_scoring = cubic_scoring

    def _configure_linear_scoring(self) -> None:
        """Configures the linear scoring profile.

        This method calculates the coefficients for the linear scoring
        function and sets the '_linear_scoring' attribute
        to the resulting function.
        """
        # Central x
        xc: float = -1

        # Sets up the profile
        b: float = 0.5
        a: float = 0.5 / (-xc)

        def linear_scoring(x: float) -> float:
            return a * (x - xc) + b if (x - xc) > xc else 0

        self._linear_scoring = linear_scoring

    def configure_scoring_profiles(self) -> None:
        """Configures the appropriate scoring profile based on the 'profile' setting.

        This method initializes the scoring function
        (_cubic_scoring, _linear_scoring, or _exp_scoring)
        corresponding to the profile specified in the config.
        """
        if self.config["profile"] == "exponential":
            self._configure_exponential_scoring()
        elif self.config["profile"] == "cubic":
            self._configure_cubic_scoring()
        elif self.config["profile"] == "linear":
            self._configure_linear_scoring()


_config = _ScoreConfig()


def configure(
    yaml_file: Optional[str] = None,
    config: Optional[Dict[str, Any]] = None,
    metrics: Optional[Dict[str, Metric]] = None,
    reset: bool = False,
) -> None:
    """Configures the scoring system.

    This function sets up the scoring configuration by loading parameters from
    a YAML file (if provided), updating the configuration with additional
    parameters, and then configuring the appropriate scoring profiles.

    Args:
        yaml_file (str, optional): Path to a YAML file containing configuration parameters.
        config (Dict[str, Any], optional): Additional configuration parameters to override the YAML settings.
        metrics (Dict[str, Metric], optional): Custom metrics to be added or updated.
        reset(bool, optional): Boolean for cancelling previous configurations and start over from the defaults.
            Defaults to False.

    Raises:
        ValueError: If there are issues with the configuration parameters or compatibility between them.
    """
    if reset:
        _config.reset()
    # Overrides with parameters provided in 'yaml_file'
    if yaml_file is not None:
        _config.update_from_yaml(yaml_file, check_compatibility=False)
    # Overrides with parameters provided in argument + Checks compatibility
    _config.update_from_dict(config=config, metrics=metrics)
    # Runs configuration-dependent initializations
    _config.configure_scoring_profiles()
    _config.set_ready()
