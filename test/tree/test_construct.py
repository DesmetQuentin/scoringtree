import os
import tempfile
from pathlib import Path

import pandas as pd
import polars as pl
import pytest
from bigtree import find_full_path, preorder_iter

from scoringtree import WeightedNode
from scoringtree.tree import construct

from .bigtree_assertions import (
    assert_tree_structure_basenode_root,
    assert_tree_structure_node_root,
    assert_tree_structure_phylogenetic,
    assert_tree_structure_phylogenetic_attr,
    assert_tree_structure_weightednode_root_attr,
)


def assert_trees_are_equal(root1, root2):
    nodes1 = [node.name for node in preorder_iter(root1)]
    nodes2 = [node.name for node in preorder_iter(root2)]
    assert nodes1 == nodes2


def assert_tree_in_list(root, list_of_roots):
    nodes = [node.name for node in preorder_iter(root)]
    list_of_nodes = [[node.name for node in preorder_iter(r)] for r in list_of_roots]
    assert nodes in list_of_nodes


def assert_tree_weights_are_equal(root1, root2):
    weights1 = [node.weight for node in preorder_iter(root1)]
    weights2 = [node.weight for node in preorder_iter(root2)]
    assert weights1 == weights2


def assert_data_items_are_equal(data1, data2):
    assert type(data1) is type(data2)
    if isinstance(data1, pd.Series):
        assert (data1.values == data2.values).all()
    else:
        assert data1 == data2


def sort_children(root):
    children = root.children
    children_names = [child.name for child in children]
    children_names_sorted = sorted(children_names)
    new_children = tuple(
        children[i]
        for i in [children_names.index(child) for child in children_names_sorted]
    )
    res = root.copy()
    res.children = new_children
    return res


class TestStrToTree:
    def test_type(self):
        tree_str = "a\n├── b\n│   ├── d\n│   └── e\n│       ├── g\n│       └── h\n└── c\n    └── f"
        root = construct.str_to_tree(tree_str, tree_prefix_list=["├──", "└──"])
        assert isinstance(root, WeightedNode)


class TestListToTree:
    def test_type(self):
        path_list = ["a/b", "a/c", "a/b/d", "a/b/e", "a/c/f", "a/b/e/g", "a/b/e/h"]
        root = construct.list_to_tree(path_list)
        assert isinstance(root, WeightedNode)


class TestListToTreeByRelation:
    def test_type(self):
        relations_list = [
            ("a", "b"),
            ("a", "c"),
            ("b", "d"),
            ("b", "e"),
            ("c", "f"),
            ("e", "g"),
            ("e", "h"),
        ]
        root = construct.list_to_tree_by_relation(relations_list)
        assert isinstance(root, WeightedNode)


class TestDictToTree:
    def test_type(self):
        path_dict = {
            "a": {"age": 90},
            "a/b": {"age": 65},
            "a/c": {"age": 60},
            "a/b/d": {"age": 40},
            "a/b/e": {"age": 35},
            "a/c/f": {"age": 38},
            "a/b/e/g": {"age": 10},
            "a/b/e/h": {"age": 6},
        }
        root = construct.dict_to_tree(path_dict)
        assert isinstance(root, WeightedNode)

    def test_weight(self):
        path_dict_test = {
            "a": {},
            "a/b": {"weight": 65},
            "a/c": {"weight": 60.1},
            "a/b/d": {"weight": 40.4},
            "a/b/e": {"weight": 35},
            "a/c/f": {},
            "a/b/e/g": {"weight": 10},
            "a/b/e/h": {"weight": 6},
        }
        actual = construct.dict_to_tree(path_dict_test)
        path_dict_ref = {
            "a": {},
            "a/b": {},
            "a/c": {},
            "a/b/d": {},
            "a/b/e": {},
            "a/c/f": {},
            "a/b/e/g": {},
            "a/b/e/h": {},
        }
        expected = construct.dict_to_tree(path_dict_ref)
        for full_path, attrs in path_dict_test.items():
            if "weight" in attrs.keys():
                find_full_path(expected, full_path).weight = attrs["weight"]
        assert_tree_weights_are_equal(actual, expected)

    def test_data(self):
        path_dict = {
            "a": {},
            "a/b": {},
            "a/c": {},
            "a/b/d": {},
            "a/b/e": {},
            "a/c/f": {"data": pd.Series(data=[2, 3, 4], index=list("ABC"))},
            "a/b/e/g": {"data": pd.Series([1])},
            "a/b/e/h": {"data": pd.Series([2.4])},
        }
        root = construct.dict_to_tree(path_dict)
        for full_path, attrs in path_dict.items():
            if "data" in attrs.keys():
                assert_data_items_are_equal(
                    find_full_path(root, full_path).data, attrs["data"]
                )


class TestNestedDictToTree:
    def test_type(self):
        path_dict = {
            "name": "a",
            "age": 90,
            "children": [
                {
                    "name": "b",
                    "age": 65,
                    "children": [
                        {"name": "d", "age": 40},
                        {
                            "name": "e",
                            "age": 35,
                            "children": [
                                {"name": "g", "age": 10},
                            ],
                        },
                    ],
                },
            ],
        }
        root = construct.nested_dict_to_tree(path_dict)
        assert isinstance(root, WeightedNode)

    def test_weight(self):
        path_dict_test = {
            "name": "a",
            "weight": 90,
            "children": [
                {
                    "name": "b",
                    "weight": 65,
                    "children": [
                        {"name": "d", "weight": 40.4},
                        {
                            "name": "e",
                            "weight": 35,
                            "children": [
                                {"name": "g", "weight": 10},
                            ],
                        },
                    ],
                },
            ],
        }
        actual = construct.nested_dict_to_tree(path_dict_test)
        path_dict_ref = {
            "a": {"weight": path_dict_test["weight"]},
            "a/b": {"weight": path_dict_test["children"][0]["weight"]},
            "a/b/d": {"weight": path_dict_test["children"][0]["children"][0]["weight"]},
            "a/b/e": {"weight": path_dict_test["children"][0]["children"][1]["weight"]},
            "a/b/e/g": {
                "weight": path_dict_test["children"][0]["children"][1]["children"][0][
                    "weight"
                ]
            },
        }
        expected = construct.dict_to_tree(path_dict_ref)
        assert_tree_weights_are_equal(actual, expected)

    def test_data(self):
        path_dict = {
            "name": "a",
            "children": [
                {
                    "name": "b",
                    "children": [
                        {"name": "d"},
                        {
                            "name": "e",
                            "children": [
                                {"name": "g"},
                            ],
                        },
                    ],
                },
                {
                    "name": "c",
                    "children": [
                        {
                            "name": "f",
                            "data": pd.Series(data=[2, 3, 4], index=list("ABC")),
                        },
                    ],
                },
            ],
        }
        root = construct.nested_dict_to_tree(path_dict)
        assert_data_items_are_equal(
            find_full_path(root, "a/c/f").data,
            path_dict["children"][1]["children"][0]["data"],
        )


class TestDataframeToTree:
    def test_type(self):
        path_data = pd.DataFrame(
            [
                ["a", 90],
                ["a/b", 65],
                ["a/c", 60],
                ["a/b/d", 40],
                ["a/b/e", 35],
                ["a/c/f", 38],
                ["a/b/e/g", 10],
                ["a/b/e/h", 6],
            ],
            columns=["PATH", "age"],
        )
        root = construct.dataframe_to_tree(path_data)
        assert isinstance(root, WeightedNode)

    def test_weight(self):
        path_dict_ref = {
            "a": {},
            "a/b": {"weight": 65},
            "a/c": {"weight": 60.1},
            "a/b/d": {"weight": 40.4},
            "a/b/e": {"weight": 35},
            "a/c/f": {},
            "a/b/e/g": {"weight": 10},
            "a/b/e/h": {"weight": 6},
        }
        expected = construct.dict_to_tree(path_dict_ref)
        path_data_test = pd.DataFrame(
            [
                [k, None if "weight" not in v.keys() else v["weight"]]
                for k, v in path_dict_ref.items()
            ],
            columns=["PATH", "weight"],
        )
        actual = construct.dataframe_to_tree(path_data_test)
        assert_tree_weights_are_equal(actual, expected)

    def test_data(self):
        data_items = {
            "a/c/f": pd.Series(data=[2, 3, 4], index=list("ABC")),
            "a/b/e/g": pd.Series([1]),
            "a/b/e/h": pd.Series([2.4]),
        }
        path_data = pd.DataFrame(
            [
                ["a", None],
                ["a/b", None],
                ["a/c", None],
                ["a/b/d", None],
                ["a/b/e", None],
                ["a/c/f", data_items["a/c/f"]],
                ["a/b/e/g", data_items["a/b/e/g"]],
                ["a/b/e/h", data_items["a/b/e/h"]],
            ],
            columns=["PATH", "data"],
        )
        root = construct.dataframe_to_tree(path_data)
        for full_path, data in data_items.items():
            assert_data_items_are_equal(find_full_path(root, full_path).data, data)


class TestDataframeToTreeByRelation:
    def test_type(self):
        relation_data = pd.DataFrame(
            [
                ["a", None, 90],
                ["b", "a", 65],
                ["c", "a", 60],
                ["d", "b", 40],
                ["e", "b", 35],
                ["f", "c", 38],
                ["g", "e", 10],
                ["h", "e", 6],
            ],
            columns=["child", "parent", "age"],
        )
        root = construct.dataframe_to_tree_by_relation(relation_data)
        assert isinstance(root, WeightedNode)

    def test_weight(self):
        path_dict_ref = {
            "a": {},
            "a/b": {"weight": 65},
            "a/c": {"weight": 60.1},
            "a/b/d": {"weight": 40.4},
            "a/b/e": {"weight": 35},
            "a/c/f": {},
            "a/b/e/g": {"weight": 10},
            "a/b/e/h": {"weight": 6},
        }
        expected = construct.dict_to_tree(path_dict_ref)
        relation_data_test = pd.DataFrame(
            [
                ["a", None, None],
                ["b", "a", path_dict_ref["a/b"]["weight"]],
                ["c", "a", path_dict_ref["a/c"]["weight"]],
                ["d", "b", path_dict_ref["a/b/d"]["weight"]],
                ["e", "b", path_dict_ref["a/b/e"]["weight"]],
                ["f", "c", None],
                ["g", "e", path_dict_ref["a/b/e/g"]["weight"]],
                ["h", "e", path_dict_ref["a/b/e/h"]["weight"]],
            ],
            columns=["child", "parent", "weight"],
        )
        actual = construct.dataframe_to_tree_by_relation(relation_data_test)
        assert_tree_weights_are_equal(actual, expected)

    def test_data(self):
        data_items = {
            "a/c/f": pd.Series(data=[2, 3, 4], index=list("ABC")),
            "a/b/e/g": pd.Series([1]),
            "a/b/e/h": pd.Series([2.4]),
        }
        relation_data = pd.DataFrame(
            [
                ["a", None, None],
                ["b", "a", None],
                ["c", "a", None],
                ["d", "b", None],
                ["e", "b", None],
                ["f", "c", data_items["a/c/f"]],
                ["g", "e", data_items["a/b/e/g"]],
                ["h", "e", data_items["a/b/e/h"]],
            ],
            columns=["child", "parent", "data"],
        )
        root = construct.dataframe_to_tree_by_relation(relation_data)
        for full_path, data in data_items.items():
            assert_data_items_are_equal(find_full_path(root, full_path).data, data)


class TestPolarsToTree:
    def test_type(self):
        path_data = pl.DataFrame(
            [
                ["a", 90],
                ["a/b", 65],
                ["a/c", 60],
                ["a/b/d", 40],
                ["a/b/e", 35],
                ["a/c/f", 38],
                ["a/b/e/g", 10],
                ["a/b/e/h", 6],
            ],
            schema=["PATH", "age"],
            orient="row",
        )
        root = construct.polars_to_tree(path_data)
        assert isinstance(root, WeightedNode)

    def test_weight(self):
        path_dict_ref = {
            "a": {},
            "a/b": {"weight": 65},
            "a/c": {"weight": 60.1},
            "a/b/d": {"weight": 40.4},
            "a/b/e": {"weight": 35},
            "a/c/f": {},
            "a/b/e/g": {"weight": 10},
            "a/b/e/h": {"weight": 6},
        }
        expected = construct.dict_to_tree(path_dict_ref)
        path_data_test = pl.DataFrame(
            [
                [k, None if "weight" not in v.keys() else v["weight"]]
                for k, v in path_dict_ref.items()
            ],
            schema=["PATH", "weight"],
            orient="row",
        )
        actual = construct.polars_to_tree(path_data_test)
        assert_tree_weights_are_equal(actual, expected)

    def test_data_raises_SchemaError(self):
        with pytest.raises(pl.exceptions.SchemaError):
            pl.DataFrame(
                [
                    ["a", None],
                    ["a/b", None],
                    ["a/c", None],
                    ["a/b/d", None],
                    ["a/b/e", None],
                    ["a/c/f", pd.Series(data=[2, 3, 4], index=list("ABC"))],
                    ["a/b/e/g", 1],
                    ["a/b/e/h", 2.4],
                ],
                schema=["PATH", "data"],
                orient="row",
            )


class TestPolarsToTreeByRelation:
    def test_type(self):
        relation_data = pl.DataFrame(
            [
                ["a", None, 90],
                ["b", "a", 65],
                ["c", "a", 60],
                ["d", "b", 40],
                ["e", "b", 35],
                ["f", "c", 38],
                ["g", "e", 10],
                ["h", "e", 6],
            ],
            schema=["child", "parent", "age"],
            orient="row",
        )
        root = construct.polars_to_tree_by_relation(relation_data)
        assert isinstance(root, WeightedNode)

    def test_weight(self):
        path_dict_ref = {
            "a": {},
            "a/b": {"weight": 65},
            "a/c": {"weight": 60.1},
            "a/b/d": {"weight": 40.4},
            "a/b/e": {"weight": 35},
            "a/c/f": {},
            "a/b/e/g": {"weight": 10},
            "a/b/e/h": {"weight": 6},
        }
        expected = construct.dict_to_tree(path_dict_ref)
        relation_data_test = pl.DataFrame(
            [
                ["a", None, None],
                ["b", "a", path_dict_ref["a/b"]["weight"]],
                ["c", "a", path_dict_ref["a/c"]["weight"]],
                ["d", "b", path_dict_ref["a/b/d"]["weight"]],
                ["e", "b", path_dict_ref["a/b/e"]["weight"]],
                ["f", "c", None],
                ["g", "e", path_dict_ref["a/b/e/g"]["weight"]],
                ["h", "e", path_dict_ref["a/b/e/h"]["weight"]],
            ],
            schema=["child", "parent", "weight"],
            orient="row",
        )
        actual = construct.polars_to_tree_by_relation(relation_data_test)
        assert_tree_weights_are_equal(actual, expected)

    def test_data_raises_SchemaError(self):
        with pytest.raises(pl.exceptions.SchemaError):
            pl.DataFrame(
                [
                    ["a", None, None],
                    ["b", "a", None],
                    ["c", "a", None],
                    ["d", "b", None],
                    ["e", "b", None],
                    ["f", "c", pd.Series(data=[2, 3, 4], index=list("ABC"))],
                    ["g", "e", 1],
                    ["h", "e", 2.4],
                ],
                schema=["child", "parent", "data"],
                orient="row",
            )


class TestNewickToTree:
    """This test class is for most of it a copy of bigtree's."""

    newick_str = "((d,(g,h)e)b,(f)c)a"
    newick_str_with_attr = "((d[&&NHX:age=40],(g[&&NHX:age=10],h[&&NHX:age=6])e[&&NHX:age=35])b[&&NHX:age=65],(f[&&NHX:age=38])c[&&NHX:age=60])a[&&NHX:age=90]"

    def tearDown(self):
        self.newick_str = None
        self.newick_str_with_attr = None

    def test_newick_to_tree(self):
        root = construct.newick_to_tree(self.newick_str)
        assert_tree_structure_basenode_root(root)

    def test_newick_to_tree_empty_error(self):
        with pytest.raises(ValueError) as exc_info:
            construct.newick_to_tree("")
        assert (
            str(exc_info.value)
            == (
                "Tree string does not contain any data, check `tree_string`"  # <- bigtree's 'Constants.ERROR_NODE_STRING_EMPTY'
            )
        )

    def test_newick_to_tree_bracket_error(self):
        newick_strs_error = [
            (
                "((d:40[age=4(0],(g:10,h:6)e:35)b:65,(f:38)c:60)a:90",
                12,
            ),  # NewickCharacter.OPEN_BRACKET, state
            (
                "((d:(40,(g:10,h:6)e:35)b:65,(f:38)c:60)a:90",
                4,
            ),  # NewickCharacter.OPEN_BRACKET, current_node
            (
                "((d(:40,(g:10,h:6)e:35)b:65,(f:38)c:60)a:90",
                3,
            ),  # NewickCharacter.OPEN_BRACKET, cumulative_string
            (
                "((d:40[age=),(g:10,h:6)e:35)b:65,(f:38)c:60)a:90",
                11,
            ),  # NewickCharacter.CLOSE_BRACKET, state
            (
                "((d]:40,(g:10,h:6)e:35)b:65,(f:38)c:60)a:90",
                3,
            ),  # NewickCharacter.ATTR_END, state
            (
                "((d=:40,(g:10,h:6)e:35)b:65,(f:38)c:60)a:90",
                3,
            ),  # NewickCharacter.ATTR_KEY_VALUE, state
            (
                "((d:40[=,(g:10,h:6)e:35)b:65,(f:38)c:60)a:90",
                7,
            ),  # NewickCharacter.ATTR_KEY_VALUE, cumulative_string
            (
                "(('d:40[age=40],(g:10,h:6)e:35)b:65,(f:38)c:60)a:90",
                2,
            ),  # NewickCharacter.ATTR_QUOTE, no end quote
            (
                "((d:40[a:ge=40],(g:10,h:6)e:35)b:65,(f:38)c:60)a:90",
                8,
            ),  # NewickCharacter.SEP, state
            (
                "((d::40[age=40],(g:10,h:6)e:35)b:65,(f:38)c:60)a:90",
                4,
            ),  # NewickCharacter.SEP, current_node
            (
                "((d:40,(g:10,h:6)e:35)b:65,(f:38)c:60",
                37,
            ),  # final depth
        ]
        # for newick_str, error_idx in newick_strs_error:  # <- commented here
        for newick_str in [newick[0] for newick in newick_strs_error]:
            # with pytest.raises(ValueError) as exc_info:  # <- commented here
            with pytest.raises(ValueError):
                construct.newick_to_tree(newick_str)
            # assert str(exc_info.value) == Constants.ERROR_NODE_NEWICK_NOT_CLOSED.format(index=error_idx)  # <- commented here

    def test_newick_to_tree_length(self):
        newick_str_length = "((d:40,(g:10,h:6)e:35)b:65,(f:38)c:60)a:90"
        root = construct.newick_to_tree(newick_str_length, length_attr="age")
        assert_tree_structure_basenode_root(root)
        assert_tree_structure_weightednode_root_attr(root)  # <- modified here
        assert_tree_structure_node_root(root)

    def test_newick_to_tree_attr(self):
        root = construct.newick_to_tree(self.newick_str_with_attr)
        assert_tree_structure_basenode_root(root)
        assert_tree_structure_weightednode_root_attr(  # <- modified here
            root,
            a=("a", "90"),
            b=("b", "65"),
            c=("c", "60"),
            d=("d", "40"),
            e=("e", "35"),
            f=("f", "38"),
            g=("g", "10"),
            h=("h", "6"),
        )
        assert_tree_structure_node_root(root)

    def test_newick_to_tree_attr_no_prefix(self):
        newick_str_no_attr_prefix = "((d[age=40],(g[age=10],h[age=6])e[age=35])b[age=65],(f[age=38])c[age=60])a[age=90]"
        root = construct.newick_to_tree(newick_str_no_attr_prefix, attr_prefix="")
        assert_tree_structure_basenode_root(root)
        assert_tree_structure_weightednode_root_attr(  # <- modified here
            root,
            a=("a", "90"),
            b=("b", "65"),
            c=("c", "60"),
            d=("d", "40"),
            e=("e", "35"),
            f=("f", "38"),
            g=("g", "10"),
            h=("h", "6"),
        )
        assert_tree_structure_node_root(root)

    def test_newick_to_tree_quote_name(self):
        newick_str_no_attr_prefix = "((d[age=40],('(g)'[age=10],h[age=6])e[age=35])b[age=65],(f[age=38])c[age=60])a[age=90]"
        root = construct.newick_to_tree(newick_str_no_attr_prefix, attr_prefix="")
        assert_tree_structure_basenode_root(root)
        assert_tree_structure_weightednode_root_attr(  # <- modified here
            root,
            a=("a", "90"),
            b=("b", "65"),
            c=("c", "60"),
            d=("d", "40"),
            e=("e", "35"),
            f=("f", "38"),
            g=("(g)", "10"),
            h=("h", "6"),
        )
        assert_tree_structure_node_root(root, g="/a/b/e/(g)")

    def test_newick_to_tree_quote_attr_name(self):
        newick_str_no_attr_prefix = "((d[age=40],(g['(age)'=10],h[age=6])e[age=35])b[age=65],(f[age=38])c[age=60])a[age=90]"
        root = construct.newick_to_tree(newick_str_no_attr_prefix, attr_prefix="")
        assert_tree_structure_basenode_root(root)
        assert_tree_structure_node_root(root)

    def test_newick_to_tree_quote_attr_value(self):
        newick_str_no_attr_prefix = "((d[age=40],(g[age='[10]'],h[age=6])e[age=35])b[age=65],(f[age=38])c[age=60])a[age=90]"
        root = construct.newick_to_tree(newick_str_no_attr_prefix, attr_prefix="")
        assert_tree_structure_basenode_root(root)
        assert_tree_structure_weightednode_root_attr(  # <- modified here
            root,
            a=("a", "90"),
            b=("b", "65"),
            c=("c", "60"),
            d=("d", "40"),
            e=("e", "35"),
            f=("f", "38"),
            g=("g", "[10]"),
            h=("h", "6"),
        )
        assert_tree_structure_node_root(root)

    def test_newick_to_tree_phylogenetic(self):
        newick_str_phylogenetic = "(((ADH2:0.1[&&NHX:S=human:E=1.1.1.1],ADH1:0.11[&&NHX:S=human:E=1.1.1.1]):0.05[&&NHX:S=Primates:E=1.1.1.1:D=Y:B=100],ADHY:0.1[&&NHX:S=nematode:E=1.1.1.1],ADHX:0.12[&&NHX:S=insect:E=1.1.1.1]):0.1[&&NHX:S=Metazoa:E=1.1.1.1:D=N],(ADH4:0.09[&&NHX:S=yeast:E=1.1.1.1],ADH3:0.13[&&NHX:S=yeast:E=1.1.1.1],ADH2:0.12[&&NHX:S=yeast:E=1.1.1.1],ADH1:0.11[&&NHX:S=yeast:E=1.1.1.1]):0.1[&&NHX:S=Fungi])[&&NHX:E=1.1.1.1:D=N]"
        root = construct.newick_to_tree(newick_str_phylogenetic, length_attr="length")
        assert_tree_structure_phylogenetic(root)
        assert_tree_structure_phylogenetic_attr(root)

    def test_newick_to_tree_phylogenetic_no_length_attr(self):
        newick_str_phylogenetic = "(((ADH2:0.1[&&NHX:S=human:E=1.1.1.1],ADH1:0.11[&&NHX:S=human:E=1.1.1.1]):0.05[&&NHX:S=Primates:E=1.1.1.1:D=Y:B=100],ADHY:0.1[&&NHX:S=nematode:E=1.1.1.1],ADHX:0.12[&&NHX:S=insect:E=1.1.1.1]):0.1[&&NHX:S=Metazoa:E=1.1.1.1:D=N],(ADH4:0.09[&&NHX:S=yeast:E=1.1.1.1],ADH3:0.13[&&NHX:S=yeast:E=1.1.1.1],ADH2:0.12[&&NHX:S=yeast:E=1.1.1.1],ADH1:0.11[&&NHX:S=yeast:E=1.1.1.1]):0.1[&&NHX:S=Fungi])[&&NHX:E=1.1.1.1:D=N]"
        root = construct.newick_to_tree(newick_str_phylogenetic)
        assert_tree_structure_phylogenetic(root)
        assert_tree_structure_phylogenetic_attr(root, attrs=["B", "D", "E", "S"])

    def test_newick_to_tree_invalid_character_error(self):
        newick_strs_error = [
            (
                """((d,(g,h)e)b,(f)c)"'a'\"""",
                19,
            ),  # NewickCharacter.ATTR_QUOTE, wrong order of bracket (name)
            (
                """((d,(g,h)e)b,(f[age="'38'"])c)a""",
                21,
            ),  # NewickCharacter.ATTR_QUOTE, wrong order of bracket (attr value)
        ]
        # for newick_str, error_idx in newick_strs_error:  # <- commented here
        for newick_str in [newick[0] for newick in newick_strs_error]:
            # with pytest.raises(ValueError) as exc_info:  # <- commented here
            with pytest.raises(ValueError):
                construct.newick_to_tree(newick_str)
            # assert str(exc_info.value) == Constants.ERROR_NODE_NEWICK_NOT_CLOSED.format(index=error_idx)  # <- commented here


class TestAddedValueNewickToTree:
    def test_type(self):
        root = construct.newick_to_tree("((d,e)b,c)a")
        assert isinstance(root, WeightedNode)

    def test_weight(self):
        ref = {
            "a": {},
            "a/b": {"weight": 65},
            "a/c": {"weight": 60},
            "a/b/d": {"weight": 40},
            "a/b/e": {"weight": 35},
        }
        expected = construct.dict_to_tree(ref)
        actual = construct.newick_to_tree(
            f"((d:{ref['a/b/d']['weight']},e:{ref['a/b/e']['weight']})b:{ref['a/b']['weight']},c:{ref['a/c']['weight']})a"
        )
        assert_tree_weights_are_equal(actual, expected)


class TestBashToTree:
    def test_type(self):
        root = construct.bash_to_tree("a/{b/{d,e},c}")
        assert isinstance(root, WeightedNode)

    def test_structure(self):
        actual = construct.bash_to_tree("a/{b/{d,e},c}")
        expected = construct.newick_to_tree("((d,e)b,c)a")
        assert_trees_are_equal(actual, expected)


class TestRemoveComments:
    def test_nocomment(self):
        line = "no comment"
        actual = construct._remove_comments(line)
        expected = line
        assert actual == expected

    def test_nocomment_quoteph(self):
        line = "no comment __QUOTE__"
        actual = construct._remove_comments(line, quote_ph="__QUOTE__")
        expected = line
        assert actual == expected

    def test_nocomment_unpaired(self):
        line = "no 'comment"
        actual = construct._remove_comments(line)
        expected = line
        assert actual == expected

    def test_quoteph_raises_ValueError(self):
        line = "line with __QUOTE__ # comment"
        with pytest.raises(ValueError):
            construct._remove_comments(line)

    def test_unpaired(self):
        line = "line '#\" comment"
        actual = construct._remove_comments(line)
        expected = "line '"
        assert actual == expected

    def test_as_expected(self):
        line = "line 'quoted'   # comment 'quoted'       "
        actual = construct._remove_comments(line)
        expected = "line 'quoted'"
        assert actual == expected

    def test_as_expected_commented_commentchar(self):
        line = "line 'quoted'   \"#\" fake comment # actual comment 'quoted'       "
        actual = construct._remove_comments(line)
        expected = "line 'quoted'   \"#\" fake comment"
        assert actual == expected


class TestFileToTree:
    def test_structure_str(self):
        tree_format_kwargs = dict(
            tree_prefix_list=["├──", "└──"],
        )

        tree_str = "a\n├── b\n│   ├── d\n│   └── e\n│       ├── g\n│       └── h\n└── c\n    └── f"
        expected = construct.str_to_tree(tree_str, **tree_format_kwargs)

        with tempfile.TemporaryDirectory() as d:
            fn = os.path.join(d, "tmp.txt")
            lines = [
                "a\n",
                "├── b\n",
                "│   ├── d   # one comment about node 'd'\n",
                "│   └── e\n",
                "│       ├── g # another comment\n",
                "│       └── h\n",
                "└── c\n",
                "    └── f",
            ]
            with open(fn, "w", encoding="utf-8") as f:
                f.writelines(lines)
            actual = construct.file_to_tree(
                fn, tree_format="str", tree_format_kwargs=tree_format_kwargs
            )

        assert_trees_are_equal(actual, expected)

    def test_structure_newick(self):
        expected = construct.newick_to_tree("((d,e)b,c)a")

        with tempfile.TemporaryDirectory() as d:
            fn = os.path.join(d, "tmp.txt")
            lines = [
                "(\n",
                "   (\n",
                "       d,  # one comment about node 'd'\n",
                "       e\n",
                "   )b,\n",
                "   c # another comment\n",
                ")a",
            ]
            with open(fn, "w") as f:
                f.writelines(lines)
            actual = construct.file_to_tree(fn, tree_format="newick")

        assert_trees_are_equal(actual, expected)

    def test_weight_newick(self):
        expected = construct.newick_to_tree("((d:40,e:35)b:65,c:60)a")

        with tempfile.TemporaryDirectory() as d:
            fn = os.path.join(d, "tmp.txt")
            lines = [
                "(\n",
                "   (\n",
                "       d:40,  # one comment about node 'd'\n",
                "       e:35\n",
                "   )b:65,\n",
                "   c:60 # another comment\n",
                ")a",
            ]
            with open(fn, "w") as f:
                f.writelines(lines)
            actual = construct.file_to_tree(fn, tree_format="newick")

        assert_tree_weights_are_equal(actual, expected)

    def test_structure_bash(self):
        expected = construct.bash_to_tree("a/{b/{d,e},c}")

        with tempfile.TemporaryDirectory() as d:
            fn = os.path.join(d, "tmp.txt")
            lines = [
                "a/{\n",
                "    b/{\n",
                "        d,  # one comment about node 'd'\n",
                "        e\n",
                "    },\n",
                "    c # another comment\n",
                "}",
            ]
            with open(fn, "w") as f:
                f.writelines(lines)
            actual = construct.file_to_tree(fn, tree_format="bash")

        assert_trees_are_equal(actual, expected)

    def test_nocomment(self):
        expected = construct.bash_to_tree("a/{b/{d,e},c}")

        with tempfile.TemporaryDirectory() as d:
            fn = os.path.join(d, "tmp.txt")
            lines = [
                "a/{\n",
                "    b/{\n",
                "        d,  \n",
                "        e\n",
                "    },\n",
                "    c   \n",
                "}",
            ]
            with open(fn, "w") as f:
                f.writelines(lines)
            actual = construct.file_to_tree(
                fn, tree_format="bash", file_has_comments=False
            )

        assert_trees_are_equal(actual, expected)

    def test_withquotes(self):
        expected = construct.bash_to_tree("a/{b/{d d,e},c}")

        with tempfile.TemporaryDirectory() as d:
            fn = os.path.join(d, "tmp.txt")
            lines = [
                "a/{\n",
                "    b/{\n",
                "        'd d',\n",
                "        e\n",
                "    },\n",
                "    c\n",
                "}",
            ]
            with open(fn, "w") as f:
                f.writelines(lines)
            actual = construct.file_to_tree(fn, tree_format="bash")

        assert_trees_are_equal(actual, expected)

    def test_nodetype_in_treeformatkwargs(self):
        expected = construct.bash_to_tree("a/{b/{d,e},c}")

        with tempfile.TemporaryDirectory() as d:
            fn = os.path.join(d, "tmp.txt")
            lines = [
                "a/{\n",
                "    b/{\n",
                "        d,\n",
                "        e\n",
                "    },\n",
                "    c\n",
                "}",
            ]
            with open(fn, "w") as f:
                f.writelines(lines)
            actual = construct.file_to_tree(
                fn,
                tree_format="bash",
                tree_format_kwargs=dict(node_type=WeightedNode),
            )

        assert_trees_are_equal(actual, expected)

    def test_wrong_treeformat_raises_ValueError(self):
        with pytest.raises(ValueError):
            with tempfile.TemporaryDirectory() as d:
                fn = os.path.join(d, "tmp.txt")
                lines = [
                    "a/{\n",
                    "    b/{\n",
                    "        d,\n",
                    "        e\n",
                    "    },\n",
                    "    c\n",
                    "}",
                ]
                with open(fn, "w") as f:
                    f.writelines(lines)
                construct.file_to_tree(fn, tree_format="mistake")


class TestDirToTree:
    def test_type(self):
        st_directory = Path(__file__).parent.parent
        root = construct.dir_to_tree(st_directory)
        assert isinstance(root, WeightedNode)

    @pytest.mark.parametrize("suffix", ["", "/", "//", "/."])
    def test_root_is_the_directory_whatever_the_way_to_write_it(self, tmp_path, suffix):
        (tmp_path / "project" / "docs" / "api").mkdir(parents=True)
        root = construct.dir_to_tree(str(tmp_path / "project") + suffix)
        assert root.name == "project"
        assert [node.path_name for node in preorder_iter(root)] == [
            "/project",
            "/project/docs",
            "/project/docs/api",
        ]

    def test_current_directory(self, tmp_path, monkeypatch):
        (tmp_path / "project" / "docs").mkdir(parents=True)
        monkeypatch.chdir(tmp_path / "project")
        assert construct.dir_to_tree(".").name == "project"
        assert construct.dir_to_tree("../project").name == "project"

    def test_directory_without_subdirectories_is_a_single_node(self, tmp_path):
        (tmp_path / "empty").mkdir()
        root = construct.dir_to_tree(str(tmp_path / "empty"))
        assert root.name == "empty"
        assert root.is_leaf

    def test_structure(self):
        test_directory = Path(__file__).parent.parent
        actual = sort_children(construct.dir_to_tree(test_directory))
        expected_list = [
            sort_children(construct.bash_to_tree("test/{score,tree,utils}"))
        ]
        expected_list.extend(
            [
                sort_children(
                    construct.bash_to_tree(
                        "test/{__pycache__,score/__pycache__,tree/__pycache__,utils/__pycache__}"
                    )
                ),
                sort_children(
                    construct.bash_to_tree(
                        "test/{__pycache__,score,tree/__pycache__,utils/__pycache__}"
                    )
                ),
                sort_children(
                    construct.bash_to_tree(
                        "test/{__pycache__,score/__pycache__,tree,utils/__pycache__}"
                    )
                ),
                sort_children(
                    construct.bash_to_tree(
                        "test/{__pycache__,score/__pycache__,tree/__pycache__,utils}"
                    )
                ),
                sort_children(
                    construct.bash_to_tree(
                        "test/{__pycache__,score,tree,utils/__pycache__}"
                    )
                ),
                sort_children(
                    construct.bash_to_tree(
                        "test/{__pycache__,score/__pycache__,tree,utils}"
                    )
                ),
                sort_children(
                    construct.bash_to_tree(
                        "test/{__pycache__,score,tree/__pycache__,utils}"
                    )
                ),
                sort_children(
                    construct.bash_to_tree(
                        "test/{score/__pycache__,tree/__pycache__,utils/__pycache__}"
                    )
                ),
                sort_children(
                    construct.bash_to_tree(
                        "test/{score,tree/__pycache__,utils/__pycache__}"
                    )
                ),
                sort_children(
                    construct.bash_to_tree(
                        "test/{score/__pycache__,tree,utils/__pycache__}"
                    )
                ),
                sort_children(
                    construct.bash_to_tree(
                        "test/{score/__pycache__,tree/__pycache__,utils}"
                    )
                ),
                sort_children(
                    construct.bash_to_tree("test/{score,tree,utils/__pycache__}")
                ),
                sort_children(
                    construct.bash_to_tree("test/{score/__pycache__,tree,utils}")
                ),
                sort_children(
                    construct.bash_to_tree("test/{score,tree/__pycache__,utils}")
                ),
            ]
        )
        assert_tree_in_list(actual, expected_list)


def test_file_to_tree_does_not_mutate_tree_format_kwargs(tmp_path):
    file = tmp_path / "tree.sh"
    file.write_text("a/{b,c}", encoding="utf-8")
    kwargs = {"node_type": construct.WeightedNode}
    construct.file_to_tree(file, tree_format_kwargs=kwargs)
    assert kwargs == {"node_type": construct.WeightedNode}


def test_bash_to_tree_empty_string_raises_ValueError():
    with pytest.raises(ValueError):
        construct.bash_to_tree("")
