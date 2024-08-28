import os
import tempfile
from pathlib import Path

import pandas as pd
import polars as pl
import pytest

import scoringtree as st
from scoringtree.tree.construct import (
    bash_to_tree,
    dataframe_to_tree,
    dataframe_to_tree_by_relation,
    dict_to_tree,
    dir_to_tree,
    file_to_tree,
    list_to_tree,
    list_to_tree_by_relation,
    nested_dict_to_tree,
    newick_to_tree,
    polars_to_tree,
    polars_to_tree_by_relation,
    str_to_tree,
)


def assert_trees_are_equal(root1, root2):
    nodes1 = [node.name for node in st.preorder_iter(root1)]
    nodes2 = [node.name for node in st.preorder_iter(root2)]
    assert nodes1 == nodes2


def assert_tree_weights_are_equal(root1, root2):
    weights1 = [node.weight for node in st.preorder_iter(root1)]
    weights2 = [node.weight for node in st.preorder_iter(root2)]
    assert weights1 == weights2


def assert_data_items_are_equal(data1, data2):
    assert type(data1) is type(data2)
    if isinstance(data1, pd.Series) or isinstance(data2, pd.Series):
        assert (data1.values == data2.values).all()
    else:
        assert data1 == data2


def test_str_to_tree_type():
    tree_str = (
        "a\n├── b\n│   ├── d\n│   └── e\n│       ├── g\n│       └── h\n└── c\n    └── f"
    )
    root = str_to_tree(tree_str, tree_prefix_list=["├──", "└──"])
    assert isinstance(root, st.WeightedNode)


def test_list_to_tree_type():
    path_list = ["a/b", "a/c", "a/b/d", "a/b/e", "a/c/f", "a/b/e/g", "a/b/e/h"]
    root = list_to_tree(path_list)
    assert isinstance(root, st.WeightedNode)


def test_list_to_tree_by_relation_type():
    relations_list = [
        ("a", "b"),
        ("a", "c"),
        ("b", "d"),
        ("b", "e"),
        ("c", "f"),
        ("e", "g"),
        ("e", "h"),
    ]
    root = list_to_tree_by_relation(relations_list)
    assert isinstance(root, st.WeightedNode)


def test_dict_to_tree_type():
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
    root = dict_to_tree(path_dict)
    assert isinstance(root, st.WeightedNode)


def test_dict_to_tree_weight():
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
    root_test = dict_to_tree(path_dict_test)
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
    root_ref = dict_to_tree(path_dict_ref)
    for full_path, attrs in path_dict_test.items():
        if "weight" in attrs.keys():
            st.find_full_path(root_ref, full_path).weight = attrs["weight"]
    assert_tree_weights_are_equal(root_test, root_ref)


def test_dict_to_tree_data():
    path_dict = {
        "a": {},
        "a/b": {},
        "a/c": {},
        "a/b/d": {},
        "a/b/e": {},
        "a/c/f": {"data": pd.Series(data=[2, 3, 4], index=list("ABC"))},
        "a/b/e/g": {"data": 1},
        "a/b/e/h": {"data": 2.4},
    }
    root = dict_to_tree(path_dict)
    for full_path, attrs in path_dict.items():
        if "data" in attrs.keys():
            assert_data_items_are_equal(
                st.find_full_path(root, full_path).data, attrs["data"]
            )


def test_nested_dict_to_tree_type():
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
    root = nested_dict_to_tree(path_dict)
    assert isinstance(root, st.WeightedNode)


def test_nested_dict_to_tree_weight():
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
    root_test = nested_dict_to_tree(path_dict_test)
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
    root_ref = dict_to_tree(path_dict_ref)
    assert_tree_weights_are_equal(root_test, root_ref)


def test_nested_dict_to_tree_data():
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
    root = nested_dict_to_tree(path_dict)
    assert_data_items_are_equal(
        st.find_full_path(root, "a/c/f").data,
        path_dict["children"][1]["children"][0]["data"],
    )


def test_dataframe_to_tree_type():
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
    root = dataframe_to_tree(path_data)
    assert isinstance(root, st.WeightedNode)


def test_dataframe_to_tree_weight():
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
    root_ref = dict_to_tree(path_dict_ref)
    path_data_test = pd.DataFrame(
        [
            [k, None if "weight" not in v.keys() else v["weight"]]
            for k, v in path_dict_ref.items()
        ],
        columns=["PATH", "weight"],
    )
    root_test = dataframe_to_tree(path_data_test)
    assert_tree_weights_are_equal(root_test, root_ref)


def test_dataframe_to_tree_data():
    data_items = {
        "a/c/f": pd.Series(data=[2, 3, 4], index=list("ABC")),
        "a/b/e/g": 1,
        "a/b/e/h": 2.4,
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
    root = dataframe_to_tree(path_data)
    for full_path, data in data_items.items():
        assert_data_items_are_equal(st.find_full_path(root, full_path).data, data)


def test_dataframe_to_tree_by_relation_type():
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
    root = dataframe_to_tree_by_relation(relation_data)
    assert isinstance(root, st.WeightedNode)


def test_dataframe_to_tree_by_relation_weight():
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
    root_ref = dict_to_tree(path_dict_ref)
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
    root_test = dataframe_to_tree_by_relation(relation_data_test)
    assert_tree_weights_are_equal(root_test, root_ref)


def test_dataframe_to_tree_by_relation_data():
    data_items = {
        "a/c/f": pd.Series(data=[2, 3, 4], index=list("ABC")),
        "a/b/e/g": 1,
        "a/b/e/h": 2.4,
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
    root = dataframe_to_tree_by_relation(relation_data)
    for full_path, data in data_items.items():
        assert_data_items_are_equal(st.find_full_path(root, full_path).data, data)


def test_polars_to_tree_type():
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
    root = polars_to_tree(path_data)
    assert isinstance(root, st.WeightedNode)


def test_polars_to_tree_weight():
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
    root_ref = dict_to_tree(path_dict_ref)
    path_data_test = pl.DataFrame(
        [
            [k, None if "weight" not in v.keys() else v["weight"]]
            for k, v in path_dict_ref.items()
        ],
        schema=["PATH", "weight"],
        orient="row",
    )
    root_test = polars_to_tree(path_data_test)
    assert_tree_weights_are_equal(root_test, root_ref)


def test_polars_to_tree_data_raises_SchemaError():
    with pytest.raises(pl.exceptions.SchemaError):
        path_data = pl.DataFrame(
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
        del path_data


def test_polars_to_tree_by_relation_type():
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
    root = polars_to_tree_by_relation(relation_data)
    assert isinstance(root, st.WeightedNode)


def test_polars_to_tree_by_relation_weight():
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
    root_ref = dict_to_tree(path_dict_ref)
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
    root_test = polars_to_tree_by_relation(relation_data_test)
    assert_tree_weights_are_equal(root_test, root_ref)


def test_polars_to_tree_by_relation_data_raises_SchemaError():
    with pytest.raises(pl.exceptions.SchemaError):
        relation_data = pl.DataFrame(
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
        del relation_data


def test_newick_to_tree_type():
    root = newick_to_tree("((d,e)b,c)a")
    assert isinstance(root, st.WeightedNode)


def test_newick_to_tree_weight():
    ref = {
        "a": {},
        "a/b": {"weight": 65},
        "a/c": {"weight": 60},
        "a/b/d": {"weight": 40},
        "a/b/e": {"weight": 35},
    }
    root_ref = dict_to_tree(ref)
    root_test = newick_to_tree(
        f"((d:{ref['a/b/d']['weight']},e:{ref['a/b/e']['weight']})b:{ref['a/b']['weight']},c:{ref['a/c']['weight']})a"
    )
    assert_tree_weights_are_equal(root_test, root_ref)


def test_bash_to_tree_type():
    root = bash_to_tree("a/{b/{d,e},c}")
    assert isinstance(root, st.WeightedNode)


def test_file_to_tree_str():
    tree_format_kwargs = dict(
        tree_prefix_list=["├──", "└──"],
    )

    tree_str = (
        "a\n├── b\n│   ├── d\n│   └── e\n│       ├── g\n│       └── h\n└── c\n    └── f"
    )
    root_str = str_to_tree(tree_str, **tree_format_kwargs)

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
        with open(fn, "w") as f:
            f.writelines(lines)
        root_file = file_to_tree(
            fn, tree_format="str", tree_format_kwargs=tree_format_kwargs
        )

    assert_trees_are_equal(root_str, root_file)


def test_file_to_tree_newick():
    root_newick = newick_to_tree("((d:40,e:35)b:65,c:60)a")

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
        root_file = file_to_tree(fn, tree_format="newick")

    assert_trees_are_equal(root_newick, root_file)
    assert_tree_weights_are_equal(root_newick, root_file)


def test_file_to_tree_bash():
    root_bash = bash_to_tree("a/{b/{d,e},c}")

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
        root_file = file_to_tree(fn, tree_format="bash")

    assert_trees_are_equal(root_bash, root_file)


def test_dir_to_tree_type():
    st_directory = Path(st.__file__).parent
    root = dir_to_tree(st_directory)
    assert isinstance(root, st.WeightedNode)
