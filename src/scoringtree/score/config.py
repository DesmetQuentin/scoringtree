import math
import numbers
import os
from types import MappingProxyType
from typing import Any, Dict, Mapping, Optional, Tuple, Union, final

import yaml

from ..errors import ValidationError
from ._expression import compile_expression
from .metric import Metric

__all__ = ["ScoringConfig", "configure_scoring", "get_default_config"]


def _default_parameters() -> Dict[str, Any]:
    """Returns the default configuration parameters."""
    return {
        "profile": "cubic",
        "tolerance_parameter": 0,
        "cubic_steepness": 50,
        "exp_beta_bounds": (1, 30),
        "exp_beta_increments": (1, 0.1, 0.01),
        "exp_tuning_metric": "lambda score: np.std(score)",
        "exp_metric_target": "lambda metric: max(metric)",
    }


def _default_metrics() -> Dict[str, Metric]:
    """Returns the default metrics."""
    return {
        "NSD": Metric(name="NSD", bounds=(0, None), transform="lambda x: -abs(x - 1)"),
        "CC": Metric(name="CC", bounds=(-1, 1), transform="lambda x: x - 1"),
        "MB": Metric(name="MB", bounds=(None, None), transform="lambda x: -abs(x)"),
    }


def _read_yaml(
    yaml_file: Union[str, os.PathLike],
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Reads the 'config' and 'metrics' sections of a YAML file.

    Args:
        yaml_file (str): Path to the YAML configuration file.

    Returns:
        The two sections, empty if absent.

    Raises:
        OSError: If the file cannot be read.
        ValidationError: If the file is not valid YAML or UTF-8 text, is not a YAML
            mapping, holds any other section
            than 'config' and 'metrics', or if a section is not a mapping.
    """
    try:
        with open(yaml_file, "r", encoding="utf-8") as file:
            data = yaml.safe_load(file) or {}
    except yaml.YAMLError as error:
        raise ValidationError(f"'{yaml_file}' is not valid YAML: {error}") from error
    except UnicodeDecodeError as error:
        raise ValidationError(
            f"'{yaml_file}' must be a UTF-8 text file: {error}"
        ) from error
    if not isinstance(data, dict):
        raise ValidationError(
            f"'{yaml_file}' must hold the mappings 'config' and 'metrics', "
            f"not a {type(data).__name__}."
        )
    unknown = set(data) - {"config", "metrics"}
    if unknown:
        raise ValidationError(
            f"Unknown section(s) {sorted(unknown)} in '{yaml_file}' "
            "(expected 'config' and 'metrics')."
        )
    for section in ("config", "metrics"):
        if data.get(section) is not None and not isinstance(data[section], dict):
            raise ValidationError(
                f"The section '{section}' of '{yaml_file}' must be a mapping, "
                f"not a {type(data[section]).__name__}."
            )
    return data.get("config") or {}, data.get("metrics") or {}


_METRIC_KEYS = frozenset({"name", "bounds", "transform"})


def _to_metrics(metrics: Mapping[str, Any]) -> Dict[str, Metric]:
    """Builds Metric objects from the entries given as dictionaries."""
    result = {}
    for name, metric in metrics.items():
        if not isinstance(metric, Metric):
            if metric is not None and not isinstance(metric, Mapping):
                raise ValidationError(
                    f"The metric '{name}' must be a Metric or a mapping with "
                    f"{sorted(_METRIC_KEYS)}, not {metric!r}."
                )
            specification = dict(metric or {})
            unexpected = set(specification) - _METRIC_KEYS
            if unexpected:
                raise ValidationError(
                    f"Unknown key(s) {sorted(unexpected)} for the metric '{name}' "
                    f"(expected among {sorted(_METRIC_KEYS)})."
                )
            specification.setdefault("name", name)
            metric = Metric(**specification)
        if metric.name != name:
            raise ValidationError(
                f"The metric given as '{name}' is named '{metric.name}': both must match."
            )
        result[name] = metric
    return result


def _check_real(key: str, value: Any) -> None:
    """Checks that a parameter is a finite real number.

    Raises:
        TypeError: If the value is not a real number.
        ValidationError: If the value is NaN or infinite.
    """
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        hint = (
            " (YAML reads 1e-3 as a string: write 1.0e-3)"
            if isinstance(value, str)
            else ""
        )
        raise TypeError(f"Provided '{key}' ({value!r}) must be a real number{hint}.")
    if not math.isfinite(value):
        raise ValidationError(f"Provided '{key}' ({value}) must be finite.")


def _check_real_sequence(key: str, value: Any) -> None:
    """Checks that a parameter is a list or tuple of finite real numbers.

    Raises:
        TypeError: If the value is not a list or a tuple, or holds other values than real numbers.
        ValidationError: If a number is NaN or infinite.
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
        ValidationError: If any of the following conditions are met:
            - A numeric parameter is NaN or infinite.
            - A key is unknown.
            - The 'profile' parameter is not one of "exponential", "cubic", or "linear".
            - The 'cubic_steepness' parameter is not between 0 and 100 (inclusive).
            - The 'tolerance_parameter' parameter is not between 0 and 1 (exclusive for 1).
            - The 'exp_beta_bounds' parameter is not a pair of values or the lower bound is not strictly less than the upper bound.
            - The 'exp_beta_increments' parameter is an empty list, contains values which are not strictly positive, or is not in decreasing order.
            - The 'exp_metric_target' or 'exp_tuning_metric' parameters are strings which are not a valid expression (see 'Metric' for the allowed syntax).
    """
    valid_keys = _default_parameters().keys()
    for key, value in config.items():
        if key not in valid_keys:
            raise ValidationError(
                f"Unknown configuration key '{key}' (valid keys: {sorted(valid_keys)})."
            )

        elif key == "profile":
            if not isinstance(value, str) or value not in {
                "exponential",
                "cubic",
                "linear",
            }:
                raise ValidationError(
                    f"Provided '{key}' ({value}) not in {tuple(['exponential', 'cubic', 'linear'])}."
                )

        elif key == "cubic_steepness":
            _check_real(key, value)
            if value < 0 or value > 100:
                raise ValidationError(
                    f"Provided '{key}' ({value}) out of range (must range between 0 and 100)."
                )

        elif key == "tolerance_parameter":
            _check_real(key, value)
            if value < 0 or value >= 1:
                raise ValidationError(
                    f"Provided '{key}' ({value}) out of range (must range between 0 and 1, excluding 1)."
                )

        elif key == "exp_beta_bounds":
            _check_real_sequence(key, value)
            if len(value) != 2:
                raise ValidationError(f"Provided '{key}' ({value}) is not a pair.")
            if value[1] <= value[0]:
                raise ValidationError(
                    f"Provided '{key}' ({value}) inconsistent (lower bound is needed first)."
                )
            if value[0] < 1 or value[1] < 1:
                raise ValidationError(
                    f"Provided '{key}' ({value}) out of range (bounds must be at least 1)."
                )

        elif key == "exp_beta_increments":
            _check_real_sequence(key, value)
            if len(value) == 0:
                raise ValidationError(f"Provided '{key}' ({value}) is empty.")
            if len(value) > 1 and not all(
                value[i] < value[i - 1] for i in range(1, len(value))
            ):
                raise ValidationError(
                    f"Provided '{key}' ({value}) inconsistent (must be in decreasing order)."
                )
            if any(v <= 0 for v in value):
                raise ValidationError(
                    f"Provided '{key}' ({value}) out of range (must be strictly positive)."
                )

        else:  # 'exp_metric_target' or 'exp_tuning_metric', the only keys left
            if isinstance(value, str):
                try:
                    compile_expression(value)
                except ValueError as e:
                    raise ValidationError(
                        f"Provided '{key}' ({value}) is rejected: {e}."
                    ) from e
            elif not callable(value):
                raise TypeError(
                    f"Invalid type for provided '{key}' ({value}) (must be a lambda string or a callable function)."
                )


def _check_compatibility(parameters: Mapping[str, Any]) -> None:
    """Verifies compatibility between 'exp_beta_increments' and 'exp_beta_bounds'.

    Raises:
        ValidationError: If the parameters are incompatible (first increment larger than
            half the range: the grid of betas needs a point strictly inside the range
            for the search to converge).
    """
    if parameters["exp_beta_increments"][0] > (
        parameters["exp_beta_bounds"][1] - parameters["exp_beta_bounds"][0]
    ) / 2 * (1 + 1e-12):
        raise ValidationError(
            "Incompatible 'exp_beta_increments' "
            f"({parameters['exp_beta_increments']}) and 'exp_beta_bounds' "
            f"({parameters['exp_beta_bounds']}): the first increment must be "
            "at most half the range."
        )


def _merge(
    base_parameters: Mapping[str, Any],
    metrics: Mapping[str, Metric],
    yaml_file: Optional[Union[str, os.PathLike]],
    parameters: Optional[Mapping[str, Any]],
    new_metrics: Optional[Mapping[str, Union[Metric, Mapping[str, Any]]]],
) -> Tuple[Dict[str, Any], Dict[str, Metric]]:
    """Overrides parameters and metrics, first from the file, then from the arguments.

    Nothing is modified: the result is new, and every override is checked.
    """
    file_config: Dict[str, Any] = {}
    file_metrics: Dict[str, Any] = {}
    if yaml_file is not None:
        file_config, file_metrics = _read_yaml(yaml_file)
    if parameters is not None and not isinstance(parameters, Mapping):
        raise TypeError(
            f"'parameters' must be a mapping, not {type(parameters).__name__}."
        )
    overrides = {**file_config, **(parameters or {})}
    _check_config_validity(file_config)
    _check_config_validity(overrides)

    merged = {**base_parameters, **overrides}
    # Sequences become tuples, so that nothing can be modified in place
    for key in ("exp_beta_bounds", "exp_beta_increments"):
        merged[key] = tuple(merged[key])
    _check_compatibility(merged)
    merged_metrics = {
        **metrics,
        **_to_metrics(file_metrics),
        **_to_metrics(new_metrics or {}),
    }
    return merged, merged_metrics


@final
class ScoringConfig:
    """Holds the parameters and the metrics used to compute scores.

    An instance is immutable and ready to use once created. Pass it to
    'compute_scores' or 'compute_leaf_scores' through their 'config' argument;
    without it, they use the default configuration, which 'configure_scoring'
    replaces. Use 'replace' to get a modified copy.

    It can be pickled (e.g. to score in several processes) as long as the
    metrics and the parameters are not given as lambdas: strings (see
    the string expressions of 'Metric') are fine.

    The parameters are:

    - 'profile': 'linear', 'cubic' or 'exponential'.
    - 'tolerance_parameter' (0 by default, in [0, 1)): shifts the standardized values
      towards the ideal by that fraction of the distance of the best value
      to the ideal, so that near-ideal values are not penalized. The best value
      is taken from the data being scored, even with a scaling ensemble. That is
      what keeps every score at or below 1, and it means that, unlike with the
      default 0, a nonzero tolerance makes the score of a value depend on the
      best value of the batch it is scored with.
    - 'cubic_steepness' (0 to 100), and for the exponential profile
      'exp_beta_bounds', 'exp_beta_increments', 'exp_tuning_metric' and
      'exp_metric_target'.

    Attributes:
        parameters (Mapping[str, Any]): Read-only parameters of the scoring profiles.
        metrics (Mapping[str, Metric]): Read-only available metrics, by name.
    """

    __slots__ = ("_parameters", "_metrics")
    _parameters: Mapping[str, Any]
    _metrics: Mapping[str, Metric]

    def __init__(
        self,
        yaml_file: Optional[Union[str, os.PathLike]] = None,
        *,
        parameters: Optional[Mapping[str, Any]] = None,
        metrics: Optional[Mapping[str, Union[Metric, Mapping[str, Any]]]] = None,
    ) -> None:
        """Creates a configuration from the defaults and the given overrides.

        Args:
            yaml_file (str, optional): Path to a YAML file containing configuration parameters.
            parameters (Dict[str, Any], optional): Parameters overriding the YAML settings.
            metrics (Dict[str, Any], optional): Metrics to add or replace, as
                'Metric' objects or dictionaries of their arguments.

        Raises:
            TypeError: If a parameter, or a metric, has an invalid type.
            ValidationError: If there are issues with the parameters or compatibility between them.
            OSError: If the YAML file cannot be read.
        """
        merged, merged_metrics = _merge(
            _default_parameters(), _default_metrics(), yaml_file, parameters, metrics
        )
        self._store(merged, merged_metrics)

    def _store(self, parameters: Dict[str, Any], metrics: Dict[str, Metric]) -> None:
        object.__setattr__(self, "_parameters", MappingProxyType(parameters))
        object.__setattr__(self, "_metrics", MappingProxyType(metrics))

    @property
    def parameters(self) -> Mapping[str, Any]:
        """The parameters of the scoring profiles (read-only)."""
        return self._parameters

    @property
    def metrics(self) -> Mapping[str, Metric]:
        """The available metrics, by name (read-only)."""
        return self._metrics

    def replace(
        self,
        yaml_file: Optional[Union[str, os.PathLike]] = None,
        *,
        parameters: Optional[Mapping[str, Any]] = None,
        metrics: Optional[Mapping[str, Union[Metric, Mapping[str, Any]]]] = None,
    ) -> "ScoringConfig":
        """Returns a copy with some parameters and metrics overridden.

        The overrides are applied first from the file, then from the arguments.
        This configuration is left unchanged.

        Args:
            yaml_file (str, optional): Path to a YAML file containing configuration parameters.
            parameters (Dict[str, Any], optional): Parameters overriding the YAML settings.
            metrics (Dict[str, Any], optional): Metrics to add or replace.

        Returns:
            ScoringConfig: The new configuration.

        Raises:
            TypeError: If a parameter, or a metric, has an invalid type.
            ValidationError: If there are issues with the parameters or compatibility between them.
            OSError: If the YAML file cannot be read.
        """
        merged, merged_metrics = _merge(
            self._parameters, self._metrics, yaml_file, parameters, metrics
        )
        new = object.__new__(ScoringConfig)
        new._store(merged, merged_metrics)
        return new

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError(
            "A ScoringConfig is immutable: use 'replace' to get a modified copy."
        )

    def __delattr__(self, name: str) -> None:
        raise AttributeError(
            "A ScoringConfig is immutable: use 'replace' to get a modified copy."
        )

    def __eq__(self, other: object) -> bool:
        return (
            isinstance(other, ScoringConfig)
            and dict(self._parameters) == dict(other._parameters)
            and dict(self._metrics) == dict(other._metrics)
        )

    __hash__ = None  # type: ignore[assignment]

    def __repr__(self) -> str:
        return (
            f"ScoringConfig(parameters={dict(self._parameters)!r}, "
            f"metrics={sorted(self._metrics)!r})"
        )

    def __reduce__(self) -> Tuple[Any, ...]:
        return _restore, (dict(self._parameters), dict(self._metrics))


def _restore(parameters: Dict[str, Any], metrics: Dict[str, Metric]) -> ScoringConfig:
    """Rebuilds a pickled configuration."""
    return ScoringConfig(parameters=parameters, metrics=metrics)


# The default configuration, used when none is given
_default_config = ScoringConfig()


def get_default_config() -> ScoringConfig:
    """Returns the default configuration, which 'configure_scoring' replaces.

    Returns:
        ScoringConfig: The configuration used when none is given.
    """
    return _default_config


def configure_scoring(
    yaml_file: Optional[Union[str, os.PathLike]] = None,
    *,
    parameters: Optional[Mapping[str, Any]] = None,
    metrics: Optional[Mapping[str, Union[Metric, Mapping[str, Any]]]] = None,
    reset: bool = False,
) -> None:
    """Modifies the default scoring configuration.

    The default configuration is replaced by a new one: configurations which were
    already obtained from 'get_default_config' are not modified. Nothing changes
    if an error is raised.

    Args:
        yaml_file (str, optional): Path to a YAML file containing configuration parameters.
        parameters (Dict[str, Any], optional): Additional parameters to override the YAML settings.
        metrics (Dict[str, Any], optional): Custom metrics to be added or updated.
        reset(bool, optional): Boolean for cancelling previous configurations and start over from the defaults.
            Defaults to False.

    Raises:
        TypeError: If a parameter, or a metric, has an invalid type.
        ValidationError: If there are issues with the configuration parameters or compatibility between them.
        OSError: If the YAML file cannot be read.
    """
    global _default_config
    if reset:
        _default_config = ScoringConfig(
            yaml_file=yaml_file, parameters=parameters, metrics=metrics
        )
    else:
        _default_config = _default_config.replace(
            yaml_file=yaml_file, parameters=parameters, metrics=metrics
        )
