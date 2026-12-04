"""Exceptions raised when computing scores."""

from typing import Any, Tuple

from pandas import Series

__all__ = ["ConvergenceError"]


class ConvergenceError(RuntimeError):
    """The beta search of the exponential profile did not converge.

    Attributes:
        scores (Series): The scores obtained with the best beta found, on the
            edge of the search range. They are not the intended result.
    """

    def __init__(self, message: str, scores: Series) -> None:
        super().__init__(message)
        self.scores = scores

    def __reduce__(self) -> Tuple[Any, ...]:
        # Needed to pickle the exception, e.g. to send it across processes
        return type(self), (str(self), self.scores)
