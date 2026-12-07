"""Exceptions raised by scoringtree."""

from typing import Any, Tuple

from pandas import Series

__all__ = ["ScoringTreeError", "ValidationError", "ConvergenceError"]


class ScoringTreeError(Exception):
    """Base class of the exceptions raised on purpose by scoringtree.

    Catch it to handle any of them. Errors of the programmer (such as a wrong
    argument type) stay plain built-in exceptions like 'TypeError', and errors of
    the underlying libraries, such as bigtree's, are not wrapped.
    """


class ValidationError(ScoringTreeError, ValueError):
    """An input (data, weights, configuration, tree structure...) is invalid.

    It is a 'ValueError' too, so that code catching 'ValueError' keeps working.
    """


class ConvergenceError(ScoringTreeError, RuntimeError):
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
