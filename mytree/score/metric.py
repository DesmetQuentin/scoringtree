from typing import Callable, Tuple, Optional, Any


class Metric:
    def __init__(
        self,
        name: str = "",
        bounds: Tuple[Optional[float], Optional[float]] = (None, None),
        transform: Any = lambda x: -abs(x),
    ):
        self.name = name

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
            # Evaluate the string safely to get the callable
            self.transform = eval(transform)
        elif callable(transform):
            # If it's already a callable, store it directly
            self.transform = transform
        else:
            raise ValueError(
                f"Invalid type for provided `transform` ({transform}) for metric `{name}`: Must be a lambda string or a callable function."
            )

    def valid_data(self, data: float) -> bool:
        result = True
        if self.bounds[0]:
            result &= data >= self.bounds[0]
        if self.bounds[1]:
            result &= data <= self.bounds[1]
        return result
