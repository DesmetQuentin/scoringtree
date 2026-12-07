"""Compiles the expressions found in configurations, without running arbitrary code."""

import ast
import builtins
from typing import Any, Callable, Set, Tuple

import numpy as np

from ..errors import ValidationError

__all__ = ["Expression", "compile_expression"]

_BUILTIN_FUNCTIONS = frozenset({"abs", "float", "len", "max", "min", "sum"})

_NUMPY_FUNCTIONS = frozenset(
    {
        "abs",
        "clip",
        "exp",
        "log",
        "log10",
        "log1p",
        "max",
        "maximum",
        "mean",
        "median",
        "min",
        "minimum",
        "percentile",
        "power",
        "ptp",
        "quantile",
        "sign",
        "sqrt",
        "square",
        "std",
        "sum",
        "var",
    }
)

# Syntax elements which need no further check than their children
_PLAIN_NODES = (
    ast.BinOp,
    ast.BoolOp,
    ast.Compare,
    ast.IfExp,
    ast.List,
    ast.Tuple,
    ast.UnaryOp,
    ast.Load,
    ast.boolop,
    ast.cmpop,
    ast.operator,
    ast.unaryop,
)


def _is_numpy_function(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Name)
        and node.value.id == "np"
        and node.attr in _NUMPY_FUNCTIONS
    )


def _check(node: ast.AST, parameters: Set[str]) -> None:
    """Raises a ValidationError on anything which is not explicitly allowed."""
    if _is_numpy_function(node):
        return
    if isinstance(node, ast.Name):
        if node.id not in parameters | _BUILTIN_FUNCTIONS:
            raise ValidationError(f"name '{node.id}' is not allowed")
        return
    if isinstance(node, ast.Constant):
        if not isinstance(node.value, (bool, int, float, type(None))):
            raise ValidationError(f"constant {node.value!r} is not allowed")
        return
    if isinstance(node, ast.Call):
        is_builtin = (
            isinstance(node.func, ast.Name)
            and node.func.id in _BUILTIN_FUNCTIONS - parameters
        )
        if not (is_builtin or _is_numpy_function(node.func)):
            raise ValidationError(f"call to '{ast.unparse(node.func)}' is not allowed")
        for argument in node.args:
            _check(argument, parameters)
        for keyword in node.keywords:
            if keyword.arg is None:
                raise ValidationError("unpacking with '**' is not allowed")
            _check(keyword.value, parameters)
        return
    if not isinstance(node, _PLAIN_NODES):
        raise ValidationError(
            f"'{ast.unparse(node)}' ({type(node).__name__}) is not allowed"
        )
    for child in ast.iter_child_nodes(node):
        _check(child, parameters)


class Expression:
    """A function compiled from a string, which remembers its source.

    It is called like the function it wraps. Keeping the text makes it
    comparable (on its parsed form: spacing does not matter), readable in a
    representation, and picklable (unpickling compiles
    the text again, with the same checks).
    """

    __slots__ = ("text", "_function", "_key")

    def __init__(self, text: str, function: Callable[..., Any]) -> None:
        self.text = text
        self._function = function
        # Two spellings of the same expression (spaces, parentheses) are equal
        self._key = ast.dump(ast.parse(text.strip(), mode="eval"))

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self._function(*args, **kwargs)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Expression) and self._key == other._key

    def __hash__(self) -> int:
        return hash(self._key)

    def __repr__(self) -> str:
        return f"Expression({self.text!r})"

    def __reduce__(self) -> Tuple[Any, ...]:
        return compile_expression, (self.text,)


def compile_expression(text: str) -> Expression:
    """Turns a string into a function, accepting only a safe subset of Python.

    The string must be a lambda, or the name of an allowed NumPy function
    (e.g. "np.std"). A lambda may use its own arguments, numbers, arithmetic,
    comparisons, boolean and conditional expressions, tuples, lists, the
    functions 'abs', 'float', 'len', 'max', 'min' and 'sum', and a selection of
    NumPy functions.

    This prevents running arbitrary code. It does not protect against a
    deliberately expensive expression, such as a huge power.

    Args:
        text: The expression to compile.

    Returns:
        The corresponding function, which can be pickled.

    Raises:
        ValidationError: If the string is not valid Python, or uses anything which
            is not allowed.

    Examples:
        >>> from scoringtree.score._expression import compile_expression
        >>> compile_expression("lambda x: -abs(x - 1)")(3)
        -2
    """
    try:
        tree = ast.parse(text.strip(), mode="eval")
        body = tree.body
        if isinstance(body, ast.Lambda):
            arguments = body.args
            if (
                arguments.defaults
                or arguments.vararg
                or arguments.kwonlyargs
                or arguments.kwarg
            ):
                raise ValidationError("only plain lambda arguments are allowed")
            parameters = {a.arg for a in arguments.posonlyargs + arguments.args}
            if any(name == "np" or name.startswith("__") for name in parameters):
                raise ValidationError("reserved argument name")
            _check(body.body, parameters)
        elif not _is_numpy_function(body):
            raise ValidationError("expected a lambda or an allowed NumPy function")
    except (SyntaxError, RecursionError) as e:
        raise ValidationError(f"invalid syntax: {e}") from e

    # '__import__' is needed by NumPy to emit warnings; expressions cannot name it
    namespace = {name: getattr(builtins, name) for name in _BUILTIN_FUNCTIONS}
    namespace["__import__"] = builtins.__import__
    function = eval(
        compile(tree, "<expression>", "eval"), {"__builtins__": namespace, "np": np}
    )
    return Expression(text.strip(), function)
