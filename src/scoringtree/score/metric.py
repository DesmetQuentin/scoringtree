import math
import numbers
from dataclasses import dataclass
from typing import Callable, Optional, Tuple, Union

from ..errors import ValidationError
from ._expression import compile_expression

__all__ = ["Metric"]

Bounds = Tuple[Optional[float], Optional[float]]


@dataclass(frozen=True, init=False)
class Metric:
    """Represents a metric for evaluating performance.

    A metric is immutable and checked when it is created. It can be pickled as long
    as its transform is a string (a restricted expression, see below) or a function defined
    at the top level of a module, not a lambda.

    Transforms (and the 'exp_tuning_metric' and 'exp_metric_target' parameters of
    the configuration) can be written as strings, which is what a YAML file needs.
    A string is either a 'lambda' (e.g. "lambda x: -abs(x - 5)") or the name of a
    NumPy function (e.g. "np.std"). Only a safe subset of Python is accepted, never
    arbitrary code: the lambda's own arguments, numbers, arithmetic, comparisons,
    boolean and conditional expressions, tuples and lists, the functions 'abs',
    'float', 'len', 'max', 'min' and 'sum', and NumPy functions among 'abs', 'clip',
    'exp', 'log', 'log10', 'log1p', 'max', 'maximum', 'mean', 'median', 'min',
    'minimum', 'percentile', 'power', 'ptp', 'quantile', 'sign', 'sqrt', 'square',
    'std', 'sum' and 'var' (written 'np.<name>'). Anything else (imports, attribute
    access, other calls, strings...) raises a ValidationError.

    Attributes:
        name (str): The name of the metric. It names the 'data_type' of the leaves
            to score with it.
        bounds (Tuple[Optional[float], Optional[float]]): A pair defining the lower and upper bounds for valid metric values.
            A bound of None indicates no limit in that direction.
        transform (Callable[[float], float]): A callable function, or a lambda written as a string (restricted, see below),
            used to transform the metric's raw value into a standardized one. The result must be 0 or negative, increase with performance
            and be 0 for the ideal value. After creation, a string is replaced by the function it compiles to.

    Raises:
        TypeError: If the name is not a string, a bound is not a real number or None, or the transform is neither a string nor callable.
        ValidationError: If the name is empty, the bounds are not a pair or are inconsistent or NaN, or the transform string is rejected.
    """

    name: str
    bounds: Bounds
    transform: Callable[[float], float]

    def __init__(
        self,
        name: str,
        bounds: Bounds = (None, None),
        transform: Union[str, Callable[[float], float]] = "lambda x: -abs(x)",
    ) -> None:
        """Creates the metric, checking everything.

        The transform may be given as a string, but the attribute 'transform' is
        always the callable it compiles to.
        """
        if not isinstance(name, str):
            raise TypeError(f"The name of a metric must be a string, not {name!r}.")
        if not name:
            raise ValidationError("The name of a metric cannot be empty.")
        self._set("name", name)
        self._set("bounds", self._checked_bounds(bounds))

        if isinstance(transform, str):
            try:
                compiled: Callable[[float], float] = compile_expression(transform)
            except ValueError as e:
                raise ValidationError(
                    f"Provided 'transform' ({transform}) for metric '{name}' "
                    f"is rejected: {e}."
                ) from e
            self._set("transform", compiled)
        elif callable(transform):
            self._set("transform", transform)
        else:
            raise TypeError(
                f"Invalid type for provided 'transform' ({transform}) for metric '{name}' (must be a lambda string or a callable function)."
            )

    def _set(self, field: str, value: object) -> None:
        """Assigns a field of the frozen instance, while it is being built."""
        object.__setattr__(self, field, value)

    def _checked_bounds(self, bounds: object) -> Bounds:
        """Returns the bounds as a tuple, after checking them."""
        if not isinstance(bounds, (tuple, list)) or len(bounds) != 2:
            raise ValidationError(
                f"Provided 'bounds' ({bounds}) for metric '{self.name}' is not a pair."
            )
        lower, upper = bounds
        for bound in bounds:
            if bound is None:
                continue
            if isinstance(bound, bool) or not isinstance(bound, numbers.Real):
                raise TypeError(
                    f"Provided 'bounds' ({bounds}) for metric '{self.name}' must hold real numbers or None."
                )
            if math.isnan(bound):
                raise ValidationError(
                    f"Provided 'bounds' ({bounds}) for metric '{self.name}' cannot hold NaN."
                )
        if lower == math.inf or upper == -math.inf:
            raise ValidationError(
                f"Provided 'bounds' ({bounds}) for metric '{self.name}' leave no valid value "
                "(the lower bound cannot be +inf nor the upper bound -inf)."
            )
        if lower is not None and upper is not None and upper <= lower:
            raise ValidationError(
                f"Provided 'bounds' ({bounds}) for metric '{self.name}' inconsistent (lower bound is needed first)."
            )
        return (lower, upper)

    def standardize(self, value: float) -> float:
        """Transforms a raw value into a standardized one (0 or negative, 0 being ideal).

        Args:
            value (float): The raw value.

        Returns:
            float: The value returned by the transform of the metric.
        """
        return self.transform(value)

    def valid_data(self, data: float) -> bool:
        """Checks if a data point is valid for this metric based on its bounds.

        Args:
            data (float): The data point to check.

        Returns:
            bool: True if the data point is within the metric's bounds,
                  False otherwise.
        """
        result = True
        if self.bounds[0] is not None:
            result &= data >= self.bounds[0]
        if self.bounds[1] is not None:
            result &= data <= self.bounds[1]
        return result
