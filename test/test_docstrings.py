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


def test_the_tolerance_dependence_on_the_batch_is_documented_where_users_look():
    from scoringtree import ScoringConfig, compute_scores

    for documented in (ScoringConfig, compute_scores):
        doc = " ".join((inspect.getdoc(documented) or "").split())
        assert "tolerance_parameter" in doc and "best value" in doc


def test_the_tolerance_really_depends_on_the_batch_but_zero_does_not():
    import pandas as pd

    from scoringtree import Metric, ScoringConfig, compute_leaf_scores

    metric = Metric("m", bounds=(None, 0), transform=lambda x: x)
    reference = pd.Series([-1.0, -2.0, -3.0, -4.0])
    for tolerance, same in ((0, True), (0.5, False)):
        config = ScoringConfig(
            parameters=dict(profile="linear", tolerance_parameter=tolerance)
        )
        alone = compute_leaf_scores(
            [-2.0], metric, scale_ensemble=reference, config=config
        )
        batch = compute_leaf_scores(
            [-2.0, -0.5], metric, scale_ensemble=reference, config=config
        )
        assert bool(alone.iloc[0] == pytest.approx(batch.iloc[0])) is same


def test_weightednode_documents_what_it_adds_to_bigtree():
    doc = " ".join((inspect.getdoc(scoringtree.WeightedNode) or "").split())
    for name in ("weight", "rweight", "compound_rweight", "data_type", "bigtree"):
        assert name in doc
    for method in ("aggregate_children_data", "clear_data", "copy", "show"):
        assert method in doc
        assert callable(getattr(scoringtree.WeightedNode, method))
