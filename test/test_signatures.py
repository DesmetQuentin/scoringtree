"""Optional arguments are keyword-only, so that a call cannot silently misplace one."""

import inspect

import pandas as pd
import pytest

from scoringtree import (
    Metric,
    ScoringConfig,
    WeightedNode,
    bash_to_tree,
    compute_leaf_scores,
    compute_scores,
    configure_scoring,
    list_to_tree,
    print_tree,
)
from scoringtree.score import config, score
from scoringtree.tree import analysis, construct, export, io, modify, search
from scoringtree.utils import iterators


def public_functions(module):
    return [
        function
        for name, function in inspect.getmembers(module, inspect.isfunction)
        if not name.startswith("_") and function.__module__ == module.__name__
    ]


FUNCTIONS = [
    function
    for module in (
        score,
        config,
        construct,
        export,
        io,
        analysis,
        modify,
        search,
        iterators,
    )
    for function in public_functions(module)
] + [
    WeightedNode.__init__,
    ScoringConfig.__init__,
    ScoringConfig.replace,
]


@pytest.mark.parametrize(
    "function", FUNCTIONS, ids=lambda f: f"{f.__module__}.{f.__qualname__}"
)
def test_optional_parameters_are_keyword_only(function):
    parameters = list(inspect.signature(function).parameters.values())
    # A first parameter may be optional (e.g. a file to read), as long as it is alone
    leading = 2 if parameters and parameters[0].name == "self" else 1
    positional_optional = [
        p.name
        for p in parameters[leading:]
        if p.kind is inspect.Parameter.POSITIONAL_OR_KEYWORD
        and p.default is not inspect.Parameter.empty
    ]
    assert not positional_optional


def test_the_whole_public_surface_is_checked():
    assert len(FUNCTIONS) > 30


class TestMistakesWhichUsedToPass:
    def test_separator_cannot_be_given_as_the_second_node_argument(self):
        with pytest.raises(TypeError):
            WeightedNode("root", 2)

    def test_scale_ensemble_cannot_be_given_positionally(self):
        data = pd.Series([-1.0, -2.0])
        with pytest.raises(TypeError):
            compute_leaf_scores(data, Metric("MB"), data)

    def test_compute_scores_arguments_cannot_be_given_positionally(self):
        root = bash_to_tree("a/{b,c}")
        with pytest.raises(TypeError):
            compute_scores(root, root)

    def test_configure_scoring_accepts_a_file_but_no_other_positional(self):
        with pytest.raises(TypeError):
            configure_scoring(None, {})

    def test_separator_of_list_to_tree_must_be_named(self):
        with pytest.raises(TypeError):
            list_to_tree(["a/b"], "/")

    def test_print_tree_options_must_be_named(self):
        with pytest.raises(TypeError):
            print_tree(bash_to_tree("a/b"), "a")


class TestAnnotations:
    def test_every_public_function_has_a_return_annotation(self):
        missing = [
            f"{f.__module__}.{f.__qualname__}"
            for f in FUNCTIONS
            if inspect.signature(f).return_annotation is inspect.Signature.empty
            and f.__name__ != "__init__"
        ]
        assert not missing

    def test_paths_may_be_given_as_path_objects(self, tmp_path):
        from scoringtree import dir_to_tree, file_to_tree

        (tmp_path / "tree.sh").write_text("a/{b,c}\n")
        assert len(file_to_tree(tmp_path / "tree.sh").children) == 2
        (tmp_path / "sub").mkdir()
        assert dir_to_tree(tmp_path).name == tmp_path.name

    def test_configuration_file_may_be_a_path_object(self, tmp_path):
        (tmp_path / "c.yaml").write_text("config:\n  profile: cubic\n")
        assert ScoringConfig(tmp_path / "c.yaml").parameters["profile"] == "cubic"
        assert (
            ScoringConfig().replace(tmp_path / "c.yaml").parameters["profile"]
            == "cubic"
        )
