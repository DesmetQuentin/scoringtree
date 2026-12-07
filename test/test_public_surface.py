"""scoringtree exports its own API: bigtree's functions are imported from bigtree."""

import bigtree
import pytest

import scoringtree


def test_no_bigtree_function_is_re_exported_under_its_own_name():
    for name in dir(scoringtree):
        exported = getattr(scoringtree, name)
        if callable(exported) and name in dir(bigtree):
            assert exported is not getattr(bigtree, name), name


@pytest.mark.parametrize(
    "name",
    ["find_full_path", "find_name", "preorder_iter", "get_subtree", "tree_to_dict"],
)
def test_bigtree_helpers_are_not_part_of_the_package(name):
    assert not hasattr(scoringtree, name)
    assert not hasattr(scoringtree.tree, name)


PACKAGES = [
    scoringtree,
    scoringtree.score,
    scoringtree.tree,
    scoringtree.utils,
]


@pytest.mark.parametrize("package", PACKAGES, ids=lambda p: p.__name__)
def test_every_exported_name_exists(package):
    assert package.__all__
    assert len(set(package.__all__)) == len(package.__all__)
    for name in package.__all__:
        assert hasattr(package, name), name


@pytest.mark.parametrize("package", PACKAGES, ids=lambda p: p.__name__)
def test_every_public_function_or_class_is_listed(package):
    public = {
        name
        for name, value in vars(package).items()
        if not name.startswith("_")
        and (callable(value) and not isinstance(value, type(scoringtree)))
    }
    assert public <= set(package.__all__), public - set(package.__all__)


def test_star_import_exposes_only_the_api():
    namespace: dict = {}
    exec("from scoringtree import *", namespace)
    exposed = set(namespace) - {"__builtins__"}
    assert exposed == set(scoringtree.__all__)
    assert "version" not in exposed


def test_version_is_a_string_and_the_importer_is_private():
    assert isinstance(scoringtree.__version__, str)
    assert not hasattr(scoringtree, "version")


def test_the_configuration_function_has_one_name():
    assert scoringtree.configure_scoring is scoringtree.score.configure_scoring
    assert not hasattr(scoringtree.score, "configure")


def test_what_the_subpackages_export_is_available_at_the_top_level():
    for package in (scoringtree.score, scoringtree.tree, scoringtree.utils):
        for name in package.__all__:
            assert getattr(scoringtree, name) is getattr(package, name), name


def test_expression_compiler_is_internal():
    for package in PACKAGES:
        assert "compile_expression" not in package.__all__
        assert "Expression" not in package.__all__
        assert not hasattr(package, "compile_expression")


def test_documentation_does_not_point_to_the_internal_compiler():
    import inspect

    from scoringtree import Metric, ScoringConfig

    for documented in (Metric, ScoringConfig, ScoringConfig.__init__):
        assert "compile_expression" not in (inspect.getdoc(documented) or "")


def test_documented_expression_syntax_matches_the_allowed_one():
    import inspect

    from scoringtree import Metric
    from scoringtree.score import _expression as expression

    doc = inspect.getdoc(Metric) or ""
    for name in sorted(expression._NUMPY_FUNCTIONS):
        assert f"'{name}'" in doc, name
    for name in sorted(expression._BUILTIN_FUNCTIONS):
        assert f"'{name}'" in doc, name


def test_the_score_package_exports_all_its_errors():
    for name in ("ConvergenceError", "ScoringTreeError", "ValidationError"):
        assert name in scoringtree.score.__all__
        assert getattr(scoringtree.score, name) is getattr(scoringtree, name)


def test_the_expression_module_is_private():
    import importlib

    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("scoringtree.score.expression")
    assert importlib.import_module("scoringtree.score._expression")


def test_every_module_of_the_package_defines_its_exports():
    import importlib
    import pkgutil

    missing = []
    for info in pkgutil.walk_packages(scoringtree.__path__, "scoringtree."):
        if info.name.rsplit(".", 1)[-1].startswith("_"):
            continue
        module = importlib.import_module(info.name)
        if not hasattr(module, "__all__"):
            missing.append(info.name)
    assert not missing


def test_star_import_of_the_config_module_exports_only_its_api():
    namespace: dict = {}
    exec("from scoringtree.score.config import *", namespace)
    assert set(namespace) - {"__builtins__"} == {
        "ScoringConfig",
        "configure_scoring",
        "get_default_config",
    }
