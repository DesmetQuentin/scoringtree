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
