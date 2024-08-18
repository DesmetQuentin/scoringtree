import os
import tempfile
from pathlib import Path

import pandas as pd
import polars as pl
import pytest

import scoringtree as st
from scoringtree.tree.construct import *


def assert_trees_are_equal(root1, root2):
    nodes1 = [node.name for node in st.preorder_iter(root1)]
    nodes2 = [node.name for node in st.preorder_iter(root2)]
    assert nodes1 == nodes2


def assert_tree_weights_are_equal(root1, root2):
    weights1 = [node.weight for node in st.preorder_iter(root1)]
    weights2 = [node.weight for node in st.preorder_iter(root2)]
    assert weights1 == weights2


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
    path_dict = {
        "a": {},
        "a/b": {"weight": 65},
        "a/c": {"weight": 60.1},
        "a/b/d": {"weight": 40.4},
        "a/b/e": {"weight": 35},
        "a/c/f": {},
        "a/b/e/g": {"weight": 10},
        "a/b/e/h": {"weight": 6},
    }
    root = dict_to_tree(path_dict)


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


def test_dict_to_tree_weight_data():
    path_dict = {
        "a": {"weight": 90},
        "a/b": {"weight": 65},
        "a/c": {"weight": 60},
        "a/b/d": {"weight": 40},
        "a/b/e": {"weight": 35},
        "a/c/f": {"weight": 38},
        "a/b/e/g": {
            "weight": 10,
            "data": 4.34,
        },
        "a/b/e/h": {
            "weight": 6,
            "data": pd.Series(data=[3, 4, 5], index=list("ABC")),
        },
    }
    root = dict_to_tree(path_dict)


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
    path_dict = {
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
    root = nested_dict_to_tree(path_dict)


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


def test_nested_dict_to_tree_weight_data():
    path_dict = {
        "name": "a",
        "weight": 90,
        "children": [
            {
                "name": "b",
                "weight": 65,
                "children": [
                    {"name": "d", "weight": 40},
                    {
                        "name": "e",
                        "weight": 35,
                        "children": [
                            {"name": "g", "weight": 10, "data": 4.34},
                        ],
                    },
                ],
            },
            {
                "name": "c",
                "weight": 60,
                "children": [
                    {
                        "name": "f",
                        "weight": 38,
                        "data": pd.Series(data=[3, 4, 5], index=list("ABC")),
                    },
                ],
            },
        ],
    }
    root = nested_dict_to_tree(path_dict)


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
    path_data = pd.DataFrame(
        [
            ["a", None],
            ["a/b", 65],
            ["a/c", 60.1],
            ["a/b/d", 40.4],
            ["a/b/e", 35],
            ["a/c/f", None],
            ["a/b/e/g", 10],
            ["a/b/e/h", 6],
        ],
        columns=["PATH", "weight"],
    )
    root = dataframe_to_tree(path_data)


def test_dataframe_to_tree_data():
    path_data = pd.DataFrame(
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
        columns=["PATH", "data"],
    )
    root = dataframe_to_tree(path_data)


def test_dataframe_to_tree_weight_data():
    path_data = pd.DataFrame(
        [
            ["a", None, None],
            ["a/b", 65, None],
            ["a/c", 60, None],
            ["a/b/d", 40, None],
            ["a/b/e", 35, None],
            ["a/c/f", None, None],
            ["a/b/e/g", 10, 4.3],
            ["a/b/e/h", 11, pd.Series(data=[3, 4, 5], index=list("ABC"))],
        ],
        columns=["PATH", "weight", "data"],
    )
    root = dataframe_to_tree(path_data)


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
    relation_data = pd.DataFrame(
        [
            ["a", None, None],
            ["b", "a", 65],
            ["c", "a", 60.1],
            ["d", "b", 40.4],
            ["e", "b", 35],
            ["f", "c", None],
            ["g", "e", 10],
            ["h", "e", 6],
        ],
        columns=["child", "parent", "weight"],
    )
    root = dataframe_to_tree_by_relation(relation_data)


def test_dataframe_to_tree_by_relation_data():
    relation_data = pd.DataFrame(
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
        columns=["child", "parent", "data"],
    )
    root = dataframe_to_tree_by_relation(relation_data)


def test_dataframe_to_tree_by_relation_weight_data():
    relation_data = pd.DataFrame(
        [
            ["a", None, None, None],
            ["b", "a", 65, None],
            ["c", "a", 60, None],
            ["d", "b", 40, None],
            ["e", "b", 35, None],
            ["f", "c", None, 13.2],
            ["g", "e", 10, 22],
            ["h", "e", 11, pd.Series(data=[3, 4, 5], index=list("ABC"))],
        ],
        columns=["child", "parent", "weight", "data"],
    )
    root = dataframe_to_tree_by_relation(relation_data)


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
    path_data = pl.DataFrame(
        [
            ["a", None],
            ["a/b", 65],
            ["a/c", 60.1],
            ["a/b/d", 40.4],
            ["a/b/e", 35],
            ["a/c/f", None],
            ["a/b/e/g", 10],
            ["a/b/e/h", 6],
        ],
        schema=["PATH", "weight"],
        orient="row",
    )
    root = polars_to_tree(path_data)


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
        # root = polars_to_tree(path_data)


def test_polars_to_tree_weight_data_raises_SchemaError():
    with pytest.raises(pl.exceptions.SchemaError):
        path_data = pl.DataFrame(
            [
                ["a", None, None],
                ["a/b", 65, None],
                ["a/c", 60, None],
                ["a/b/d", 40, None],
                ["a/b/e", 35, None],
                ["a/c/f", None, None],
                ["a/b/e/g", 10, 4.3],
                ["a/b/e/h", 11, pd.Series(data=[3, 4, 5], index=list("ABC"))],
            ],
            schema=["PATH", "weight", "data"],
            orient="row",
        )
        # root = polars_to_tree(path_data)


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
    relation_data = pl.DataFrame(
        [
            ["a", None, None],
            ["b", "a", 65],
            ["c", "a", 60.1],
            ["d", "b", 40.4],
            ["e", "b", 35],
            ["f", "c", None],
            ["g", "e", 10],
            ["h", "e", 6],
        ],
        schema=["child", "parent", "weight"],
        orient="row",
    )
    root = polars_to_tree_by_relation(relation_data)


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
        # root = polars_to_tree_by_relation(relation_data)


def test_polars_to_tree_by_relation_weight_data_raises_SchemaError():
    with pytest.raises(pl.exceptions.SchemaError):
        relation_data = pl.DataFrame(
            [
                ["a", None, None, None],
                ["b", "a", 65, None],
                ["c", "a", 60, None],
                ["d", "b", 40, None],
                ["e", "b", 35, None],
                ["f", "c", None, 13.2],
                ["g", "e", 10, 22],
                ["h", "e", 11, pd.Series(data=[3, 4, 5], index=list("ABC"))],
            ],
            schema=["child", "parent", "weight", "data"],
            orient="row",
        )
        # root = polars_to_tree_by_relation(relation_data)


def test_newick_to_tree_type():
    root = newick_to_tree("((d,e)b,c)a")
    assert isinstance(root, st.WeightedNode)


def test_newick_to_tree_weight():
    root = newick_to_tree("((d:40,e:35)b:65,c:60)a")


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


if __name__ == "__main__":

    test_str_to_tree_type()

    test_list_to_tree_type()

    test_list_to_tree_by_relation_type()

    test_dict_to_tree_type()
    test_dict_to_tree_weight()
    test_dict_to_tree_data()
    test_dict_to_tree_weight_data()

    test_nested_dict_to_tree_type()
    test_nested_dict_to_tree_weight()
    test_nested_dict_to_tree_data()
    test_nested_dict_to_tree_weight_data()

    test_dataframe_to_tree_type()
    test_dataframe_to_tree_weight()
    test_dataframe_to_tree_data()
    test_dataframe_to_tree_weight_data()

    test_dataframe_to_tree_by_relation_type()
    test_dataframe_to_tree_by_relation_weight()
    test_dataframe_to_tree_by_relation_data()
    test_dataframe_to_tree_by_relation_weight_data()

    test_polars_to_tree_type()
    test_polars_to_tree_weight()
    test_polars_to_tree_data_raises_SchemaError()
    test_polars_to_tree_weight_data_raises_SchemaError()

    test_polars_to_tree_by_relation_type()
    test_polars_to_tree_by_relation_weight()
    test_polars_to_tree_by_relation_data_raises_SchemaError()
    test_polars_to_tree_by_relation_weight_data_raises_SchemaError()

    test_newick_to_tree_type()
    test_newick_to_tree_weight()

    test_bash_to_tree_type()

    test_file_to_tree_str()
    test_file_to_tree_newick()
    test_file_to_tree_bash()

    test_dir_to_tree_type()

    print("Done.")
