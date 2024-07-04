import logging
from typing import Callable, Tuple, Optional, Any

log = logging.getLogger(__name__)


class Metric:
    """Represents a metric for evaluating performance."""

    def __init__(
        self,
        name: str = "",
        bounds: Tuple[Optional[float], Optional[float]] = (None, None),
        transform: Any = lambda x: -abs(x),
    ):
        """Initializes a Metric object.

        Attributes:
            name (str): The name of the metric.
            bounds (Tuple[Optional[float], Optional[float]]):
                A tuple defining the lower and upper bounds for valid metric
                values. A bound of None indicates no limit in that direction.
            transform (Callable[[float], float]): A callable function
                (or lambda expression as a string) used to transform the
                metric's raw value.

        Raises:
            ValueError: If the provided bounds are invalid or the transform
                        is not callable.
        """
        self.name = name

        if len(bounds) != 2:
            raise ValueError(
                f"Provided `bounds` ({bounds})" +
                f"for metric `{name}` is not a pair."
            )
        if None not in bounds:
            assert bounds[0] is not None
            assert bounds[1] is not None
            if bounds[1] <= bounds[0]:
                raise ValueError(
                    f"Provided `bounds` ({bounds})" +
                    f"for metric `{name}` inconsistent" +
                    "(lower bound is needed first)."
                )
        self.bounds = bounds

        self.transform: Callable[[float], float]
        # Determines if transform is a string or a callable
        if isinstance(transform, str):
            import numpy as np  # needed for evaluation of lambda functions

            # Evaluates the string safely to get the callable
            try:
                self.transform = eval(transform)
            except (NameError, SyntaxError) as e:
                log.error(
                    f"Error evaluating transform `{transform}` " +
                    f"for metric `{self.name}`:"
                )
                log.error(str(e))
                raise ValueError(
                    f"Provided `transform` ({transform}) for metric " +
                    f"`{self.name}` has incorrect syntax."
                )
        elif callable(transform):
            # If it's already a callable, stores it directly
            self.transform = transform
        else:
            raise ValueError(
                f"Invalid type for provided `transform` ({transform}) for " +
                f"metric `{name}` " +
                "(must be a lambda string or a callable function)."
            )

    def valid_data(self, data: float) -> bool:
        """Checks if a data point is valid
           for this metric based on its bounds.

        Args:
            data (float): The data point to check.

        Returns:
            bool: True if the data point is within the metric's bounds,
                  False otherwise.
        """
        result = True
        if self.bounds[0]:
            result &= data >= self.bounds[0]
        if self.bounds[1]:
            result &= data <= self.bounds[1]
        return result
