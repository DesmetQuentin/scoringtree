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
