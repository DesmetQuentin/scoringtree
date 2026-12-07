"""Docstrings must not name arguments or mention leftovers which do not exist."""

import inspect
import re

import pytest

import scoringtree
from scoringtree.tree import construct, export

MODULES = [construct, export]


def functions():
    for module in MODULES:
        for name, function in inspect.getmembers(module, inspect.isfunction):
            if not name.startswith("_") and function.__module__ == module.__name__:
                yield function


@pytest.mark.parametrize("function", list(functions()), ids=lambda f: f.__name__)
def test_quoted_arguments_of_the_signature_style_exist(function):
    doc = inspect.getdoc(function) or ""
    parameters = set(inspect.signature(function).parameters)
    # Names written as "using 'x'" or "'x' optional argument" refer to parameters
    mentioned = set(re.findall(r"using '(\w+)'", doc)) | set(
        re.findall(r"'(\w+)' optional argument", doc)
    )
    # bigtree arguments deliberately not offered by scoringtree
    external = {"node_name_or_path", "allow_duplicates"}
    assert mentioned - external <= parameters | {"all_attrs"} | external, (
        mentioned - parameters
    )


@pytest.mark.parametrize("function", list(functions()), ids=lambda f: f.__name__)
def test_no_todo_left_in_public_docstrings(function):
    assert "TODO" not in (inspect.getdoc(function) or "")


@pytest.mark.parametrize("function", list(functions()), ids=lambda f: f.__name__)
def test_every_parameter_of_the_signature_is_documented(function):
    doc = inspect.getdoc(function) or ""
    if "Args:" not in doc:
        pytest.skip("no Args section")
    undocumented = [
        name
        for name in inspect.signature(function).parameters
        if name not in ("kwargs", "args") and not re.search(rf"\b{name}\b", doc)
    ]
    assert not undocumented


def test_documented_exceptions_include_the_ones_really_raised_by_leaf_scores():
    from scoringtree import Metric, compute_leaf_scores

    doc = inspect.getdoc(compute_leaf_scores) or ""
    for error, data in ((TypeError, {1.0, 2.0}),):
        assert error.__name__ in doc
        with pytest.raises(error):
            compute_leaf_scores(data, Metric("MB"))
    assert "ValidationError" in doc
    assert "ValidationError" in (
        inspect.getdoc(scoringtree.WeightedNode.__init__) or ""
    )
    assert "tolerance_parameter" in doc
