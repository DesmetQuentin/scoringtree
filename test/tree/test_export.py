import pandas as pd
import pytest

from scoringtree import bash_to_tree, nested_dict_to_tree
from scoringtree.tree.export import print_tree


def weighted_tree(*, with_data=False):
    e = {"name": "e", "age": 35, "weight": 35, "children": [{"name": "g"}]}
    b = {"name": "b", "weight": 65, "children": [{"name": "d", "weight": 40.4}, e]}
    root = {"name": "a", "age": 90, "children": [b]}
    if with_data:
        e["children"][0]["data"] = pd.Series([3])
        f = {"name": "f", "data": pd.Series([4.3])}
        root["children"].append({"name": "c", "weight": 60, "children": [f]})
    else:
        e["children"][0]["weight"] = 10
    return nested_dict_to_tree(root)


class TestPrintTree:
    def test_wrong_attrbracket_raises_ValueError(self, capture):
        root = bash_to_tree("a/{b,c}")
        with pytest.raises(ValueError):
            capture(print_tree, root, all_attrs=True, attr_bracket=["("])

    def test_wrong_weightsigns_raises_ValueError(self, capture):
        with pytest.raises(ValueError):
            capture(print_tree, weighted_tree(), weight_signs=["[", "]"])

    def test_weight_is_not_repeated_among_the_attributes(self, capture):
        root = weighted_tree()
        assert capture(print_tree, root, attr_list=["age", "weight"]) == capture(
            print_tree, root, attr_list=["age"]
        )

    def test_weight_omit_detail_keeps_the_share_only(self, capture):
        root = weighted_tree()
        detailed = capture(print_tree, root)
        short = capture(print_tree, root, weight_omit_detail=True)
        assert "weight=" in detailed
        assert "weight=" not in short
        assert "100%" in short

    def test_data_is_not_repeated_among_the_attributes(self, capture):
        root = weighted_tree(with_data=True)
        assert capture(
            print_tree, root, attr_list=["age", "weight", "data"]
        ) == capture(print_tree, root, attr_list=["age"])

    def test_all_attrs_is_the_list_of_all_the_attributes(self, capture):
        root = weighted_tree(with_data=True)
        listed = capture(
            print_tree, root, attr_list=["age", "weight", "data", "data_type"]
        )
        assert listed == capture(print_tree, root, all_attrs=True)

    def test_null_attributes_can_be_omitted(self, capture):
        root = weighted_tree(with_data=True)
        assert capture(
            print_tree,
            root,
            attr_list=["age", "weight", "data_type"],
            attr_omit_null=True,
        ) == capture(print_tree, root, attr_list=["age", "weight", "data"])
