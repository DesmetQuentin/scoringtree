"""bigtree's own functions work on WeightedNode trees without losing the weights."""

import pytest
from bigtree import (
    clone_tree,
    find_full_path,
    get_subtree,
    tree_to_dataframe,
    tree_to_dict,
    tree_to_nested_dict,
)

from scoringtree import WeightedNode, bash_to_tree


@pytest.fixture
def weighted_tree():
    root = bash_to_tree("a/{b,c/d}")
    find_full_path(root, "a/b").weight = 3
    find_full_path(root, "a/c").weight = 1
    return root


class TestDescribe:
    def test_includes_the_weight(self, weighted_tree):
        node = find_full_path(weighted_tree, "a/b")
        assert dict(node.describe(exclude_prefix="_"))["weight"] == 3

    def test_includes_a_missing_weight_as_None(self):
        assert dict(WeightedNode("a").describe(exclude_prefix="_"))["weight"] is None

    def test_is_sorted_by_name(self, weighted_tree):
        names = [name for name, _ in weighted_tree.describe(exclude_prefix="_")]
        assert names == sorted(names)

    def test_weight_can_be_excluded_by_name(self, weighted_tree):
        names = dict(weighted_tree.describe(exclude_attributes=["weight"]))
        assert "weight" not in names

    def test_weight_can_be_excluded_by_prefix(self, weighted_tree):
        assert "weight" not in dict(weighted_tree.describe(exclude_prefix="w"))

    def test_private_attributes_remain_hidden_by_the_underscore_prefix(
        self, weighted_tree
    ):
        names = dict(weighted_tree.describe(exclude_prefix="_"))
        assert not any(name.startswith("_") for name in names)


class TestBigtreeFunctionsKeepWeights:
    def test_tree_to_dict(self, weighted_tree):
        result = tree_to_dict(weighted_tree, all_attrs=True)
        assert result["/a/b"]["weight"] == 3
        assert result["/a/c"]["weight"] == 1
        assert result["/a/c/d"]["weight"] is None

    def test_tree_to_dataframe(self, weighted_tree):
        frame = tree_to_dataframe(weighted_tree, all_attrs=True).set_index("path")
        assert frame.loc["/a/b", "weight"] == 3
        assert frame.loc["/a/c", "weight"] == 1

    def test_tree_to_nested_dict(self, weighted_tree):
        nested = tree_to_nested_dict(weighted_tree, all_attrs=True)
        weights = {child["name"]: child["weight"] for child in nested["children"]}
        assert weights == {"b": 3, "c": 1}

    def test_clone_tree(self, weighted_tree):
        clone = clone_tree(weighted_tree, WeightedNode)
        assert isinstance(clone, WeightedNode)
        assert find_full_path(clone, "a/b").weight == 3
        assert find_full_path(clone, "a/b").rweight == 0.75

    def test_get_subtree(self, weighted_tree):
        subtree = get_subtree(weighted_tree, "c")
        assert subtree.weight == 1
        assert find_full_path(weighted_tree, "a/b").weight == 3
