import logging
from typing import Callable, Tuple, Optional, Any

log = logging.getLogger(__name__)


class Metric:
    def __init__(
        self,
        name: str = "",
        bounds: Tuple[Optional[float], Optional[float]] = (None, None),
        transform: Any = lambda x: -abs(x),
    ):
        self.name = name

        if len(bounds) != 2:
            raise ValueError(
                f"Provided `bounds` ({bounds}) for metric `{name}` is not a pair."
            )
        if None not in bounds:
            assert bounds[0] is not None
            assert bounds[1] is not None
            if bounds[1] <= bounds[0]:
                raise ValueError(
                    f"Provided `bounds` ({bounds}) for metric `{name}` inconsistent (lower bound is needed first)."
                )
        self.bounds = bounds

        self.transform: Callable[[float], float]
        # Determine if transform is a string or a callable
        if isinstance(transform, str):
            import numpy as np

            # Evaluate the string safely to get the callable
            try:
                self.transform = eval(transform)
            except:
                log.error(f"{transform} for the metric `{name}`'s `transform` does not have correct syntax.")
                raise ValueError(
                    f"Provided `transform` ({transform}) for metric `{name}` inconsistent. See `logging` errors."
                )
        elif callable(transform):
            # If it's already a callable, store it directly
            self.transform = transform
        else:
            raise ValueError(
                f"Invalid type for provided `transform` ({transform}) for metric `{name}` (must be a lambda string or a callable function)."
            )

    def valid_data(self, data: float) -> bool:
        result = True
        if self.bounds[0]:
            result &= data >= self.bounds[0]
        if self.bounds[1]:
            result &= data <= self.bounds[1]
        return result
