import copy
import math
import numbers
from typing import Any, Callable, Dict, Optional, Sequence, Tuple

import numpy as np
import yaml

from .expression import compile_expression
from .metric import Metric


def _default_parameters() -> Dict[str, Any]:
    """Returns the default configuration parameters."""
    return {
        "profile": "cubic",
        "tolerance_parameter": 0,
        "cubic_steepness": 50,
        "exp_beta_bounds": (1, 30),
        "exp_beta_increments": [1, 0.1, 0.01],
        "exp_tuning_metric": lambda score: np.std(score),
        "exp_metric_target": lambda metric: max(metric),
    }


def _default_metrics() -> Dict[str, Metric]:
    """Returns the default metrics."""
    return {
        "NSD": Metric(name="NSD", bounds=(0, None), transform="lambda x: -abs(x - 1)"),
        "CC": Metric(name="CC", bounds=(-1, 1), transform="lambda x: x - 1"),
        "MB": Metric(name="MB", bounds=(None, None), transform="lambda x: -abs(x)"),
    }


def _read_yaml(yaml_file: str) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Reads the 'config' and 'metrics' sections of a YAML file.

    Args:
        yaml_file (str): Path to the YAML configuration file.

    Returns:
        The two sections, empty if absent.

    Raises:
        ValueError: If the file holds any other section.
    """
    with open(yaml_file, "r", encoding="utf-8") as file:
        data = yaml.safe_load(file) or {}
    unknown = set(data) - {"config", "metrics"}
    if unknown:
        raise ValueError(
            f"Unknown section(s) {sorted(unknown)} in '{yaml_file}' "
            "(expected 'config' and 'metrics')."
        )
    return data.get("config") or {}, data.get("metrics") or {}


def _to_metrics(metrics: Dict[str, Any]) -> Dict[str, Metric]:
    """Builds Metric objects from the entries given as dictionaries."""
    result = {}
    for name, metric in metrics.items():
        if not isinstance(metric, Metric):
            specification = dict(metric or {})
            specification.setdefault("name", name)
            metric = Metric(**specification)
        if metric.name != name:
            raise ValueError(
                f"The metric given as '{name}' is named '{metric.name}': both must match."
            )
        result[name] = metric
    return result


def _check_real(key: str, value: Any) -> None:
    """Checks that a parameter is a finite real number.

    Raises:
        TypeError: If the value is not a real number.
        ValueError: If the value is NaN or infinite.
    """
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise TypeError(f"Provided '{key}' ({value!r}) must be a real number.")
    if not math.isfinite(value):
        raise ValueError(f"Provided '{key}' ({value}) must be finite.")


def _check_real_sequence(key: str, value: Any) -> None:
    """Checks that a parameter is a list or tuple of finite real numbers.

    Raises:
        TypeError: If the value is not a list or a tuple, or holds other values than real numbers.
        ValueError: If a number is NaN or infinite.
    """
    if not isinstance(value, (list, tuple)):
        raise TypeError(f"Provided '{key}' ({value!r}) must be a list or a tuple.")
    for item in value:
        _check_real(key, item)


def _check_config_validity(config: Dict[str, Any]) -> None:
    """Validates the configuration parameters for scoring.

    This function performs comprehensive checks on a dictionary of
    configuration parameters to ensure their validity for use in scoring
    calculations.

    Args:
        config (Dict[str, Any]): A dictionary containing the configuration parameters.

    Raises:
        TypeError: If a numeric parameter is not a real number (or a list of
            them), or if a metric expression is neither a string nor callable.
        ValueError: If any of the following conditions are met:
            - A numeric parameter is NaN or infinite.
            - A key is unknown.
            - The 'profile' parameter is not one of "exponential", "cubic", or "linear".
            - The 'cubic_steepness' parameter is not between 0 and 100 (inclusive).
            - The 'tolerance_parameter' parameter is not between 0 and 1 (exclusive for 1).
            - The 'exp_beta_bounds' parameter is not a pair of values or the lower bound is not strictly less than the upper bound.
            - The 'exp_beta_increments' parameter is an empty list, contains values which are not strictly positive, or is not in decreasing order.
            - The 'exp_metric_target' or 'exp_tuning_metric' parameters are strings rejected by 'compile_expression'.
    """
    valid_keys = _default_parameters().keys()
    for key, value in config.items():
        if key not in valid_keys:
            raise ValueError(
                f"Unknown configuration key '{key}' (valid keys: {sorted(valid_keys)})."
            )

        elif key == "profile":
            if not isinstance(value, str) or value not in {
                "exponential",
                "cubic",
                "linear",
            }:
                raise ValueError(
                    f"Provided '{key}' ({value}) not in {tuple(['exponential', 'cubic', 'linear'])}."
                )

        elif key == "cubic_steepness":
            _check_real(key, value)
            if value < 0 or value > 100:
                raise ValueError(
                    f"Provided '{key}' ({value}) out of range (must range between 0 and 100)."
                )

        elif key == "tolerance_parameter":
            _check_real(key, value)
            if value < 0 or value >= 1:
                raise ValueError(
                    f"Provided '{key}' ({value}) out of range (must range between 0 and 1, excluding 1)."
                )

        elif key == "exp_beta_bounds":
            _check_real_sequence(key, value)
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
            _check_real_sequence(key, value)
            if len(value) == 0:
                raise ValueError(f"Provided '{key}' ({value}) is empty.")
            if len(value) > 1 and not all(
                value[i] < value[i - 1] for i in range(1, len(value))
            ):
                raise ValueError(
                    f"Provided '{key}' ({value}) inconsistent (must be in decreasing order)."
                )
            if any(v <= 0 for v in value):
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


class ScoringConfig:
    """Holds the parameters and the metrics used to compute scores.

    An instance is ready to use once created. Pass it to 'compute_scores' or
    'compute_leaf_scores' through their 'config' argument; without it, they use
    the default configuration, which 'configure_scoring' modifies.

    Attributes:
        config (Dict[str, Any]): Parameters of the scoring profiles. Modify them
            with 'update', which checks them.
        metrics (Dict[str, Metric]): Available metrics, by name.
    """

    def __init__(
        self,
        yaml_file: Optional[str] = None,
        config: Optional[Dict[str, Any]] = None,
        metrics: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Creates a configuration from the defaults and the given overrides.

        Args:
            yaml_file (str, optional): Path to a YAML file containing configuration parameters.
            config (Dict[str, Any], optional): Parameters overriding the YAML settings.
            metrics (Dict[str, Any], optional): Metrics to add or replace, as
                'Metric' objects or dictionaries of their arguments.

        Raises:
            ValueError: If there are issues with the parameters or compatibility between them.
        """
        self.config: Dict[str, Any]
        self.metrics: Dict[str, Metric]
        self._cubic_scoring: Callable[[float], float]
        self._linear_scoring: Callable[[float], float]
        self._tuning_metric: Callable[[Sequence[float]], float]
        self._metric_target: Callable[[Sequence[float]], float]
        self.reset()
        self.update(yaml_file=yaml_file, config=config, metrics=metrics)

    def reset(self) -> None:
        """Goes back to the default parameters and metrics."""
        self.config = _default_parameters()
        self.metrics = _default_metrics()
        self._configure_scoring_profiles()

    def update(
        self,
        yaml_file: Optional[str] = None,
        config: Optional[Dict[str, Any]] = None,
        metrics: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Overrides parameters and metrics, first from the file, then from the arguments.

        Nothing is modified if any of the overrides is invalid.

        Args:
            yaml_file (str, optional): Path to a YAML file containing configuration parameters.
            config (Dict[str, Any], optional): Parameters overriding the YAML settings.
            metrics (Dict[str, Any], optional): Metrics to add or replace.

        Raises:
            ValueError: If there are issues with the parameters or compatibility between them.
        """
        file_config: Dict[str, Any] = {}
        file_metrics: Dict[str, Any] = {}
        if yaml_file is not None:
            file_config, file_metrics = _read_yaml(yaml_file)
        new_config = {**file_config, **(config or {})}
        _check_config_validity(file_config)
        _check_config_validity(new_config)

        candidate = copy.copy(self)
        candidate.config = {**self.config, **new_config}
        candidate.metrics = {
            **self.metrics,
            **_to_metrics(file_metrics),
            **_to_metrics(metrics or {}),
        }
        candidate._check_compatibility()
        candidate._configure_scoring_profiles()
        self.__dict__.update(candidate.__dict__)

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

    def _configure_scoring_profiles(self) -> None:
        """Builds the functions of every scoring profile from the parameters."""
        self._configure_exponential_scoring()
        self._configure_cubic_scoring()
        self._configure_linear_scoring()


# The default configuration, used when none is given
_config = ScoringConfig()


def configure(
    yaml_file: Optional[str] = None,
    config: Optional[Dict[str, Any]] = None,
    metrics: Optional[Dict[str, Any]] = None,
    reset: bool = False,
) -> None:
    """Modifies the default scoring configuration.

    Args:
        yaml_file (str, optional): Path to a YAML file containing configuration parameters.
        config (Dict[str, Any], optional): Additional configuration parameters to override the YAML settings.
        metrics (Dict[str, Any], optional): Custom metrics to be added or updated.
        reset(bool, optional): Boolean for cancelling previous configurations and start over from the defaults.
            Defaults to False.

    Raises:
        ValueError: If there are issues with the configuration parameters or compatibility between them.
    """
    if reset:
        new = ScoringConfig(yaml_file=yaml_file, config=config, metrics=metrics)
        _config.__dict__.update(new.__dict__)
    else:
        _config.update(yaml_file=yaml_file, config=config, metrics=metrics)
