import io
import sys

import pytest

from scoringtree import bash_to_tree, nested_dict_to_tree
from scoringtree.tree.export import print_tree


def capture(func, *args, **kwargs):
    output = io.StringIO()
    sys.stdout = output
    func(*args, **kwargs)
    sys.stdout = sys.__stdout__
    return output.getvalue().strip()


class TestPrintTree:
    def test_wrong_attrbracket_raises_ValueError(self):
        root = bash_to_tree("a/{b,c}")
        with pytest.raises(ValueError):
            capture(print_tree, root, all_attrs=True, attr_bracket=["("])

    def test_show_attrs_weight(self):
        path_dict = {
            "name": "a",
            "age": 90,
            "children": [
                {
                    "name": "b",
                    "weight": 65,
                    "children": [
                        {"name": "d", "weight": 40.4},
                        {
                            "name": "e",
                            "age": 35,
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
        output1 = capture(print_tree, root, attr_list=["age", "weight"])
        output2 = capture(print_tree, root, attr_list=["age"])
        assert output1 == output2

    def test_wrong_weightsigns_raises_ValueError(self):
        path_dict = {
            "name": "a",
            "age": 90,
            "children": [
                {
                    "name": "b",
                    "weight": 65,
                    "children": [
                        {"name": "d", "weight": 40.4},
                        {
                            "name": "e",
                            "age": 35,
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
        with pytest.raises(ValueError):
            capture(print_tree, root, weight_signs=["[", "]"])

    def test_weightomitdetail(self):
        path_dict = {
            "name": "a",
            "age": 90,
            "children": [
                {
                    "name": "b",
                    "weight": 65,
                    "children": [
                        {"name": "d", "weight": 40.4},
                        {
                            "name": "e",
                            "age": 35,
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
        capture(print_tree, root, weight_omit_detail=True)

    def test_show_attrs_weight_data(self):
        path_dict = {
            "name": "a",
            "age": 90,
            "children": [
                {
                    "name": "b",
                    "weight": 65,
                    "children": [
                        {"name": "d", "weight": 40.4},
                        {
                            "name": "e",
                            "age": 35,
                            "weight": 35,
                            "children": [
                                {"name": "g", "data": 3},
                            ],
                        },
                    ],
                },
                {
                    "name": "c",
                    "weight": 60,
                    "children": [
                        {"name": "f", "data": 4.3},
                    ],
                },
            ],
        }
        root = nested_dict_to_tree(path_dict)
        output1 = capture(print_tree, root, attr_list=["age", "weight", "data"])
        output2 = capture(print_tree, root, attr_list=["age"])
        assert output1 == output2

    def test_show_attrs_weight_data_datatype(self):
        path_dict = {
            "name": "a",
            "age": 90,
            "children": [
                {
                    "name": "b",
                    "weight": 65,
                    "children": [
                        {"name": "d", "weight": 40.4},
                        {
                            "name": "e",
                            "age": 35,
                            "weight": 35,
                            "children": [
                                {"name": "g", "data": 3},
                            ],
                        },
                    ],
                },
                {
                    "name": "c",
                    "weight": 60,
                    "children": [
                        {"name": "f", "data": 4.3},
                    ],
                },
            ],
        }
        root = nested_dict_to_tree(path_dict)
        output1 = capture(
            print_tree, root, attr_list=["age", "weight", "data", "data_type"]
        )
        output2 = capture(print_tree, root, all_attrs=True)
        assert output1 == output2
        output3 = capture(
            print_tree,
            root,
            attr_list=["age", "weight", "data_type"],
            attr_omit_null=True,
        )
        output4 = capture(print_tree, root, attr_list=["age", "weight", "data"])
        assert output3 == output4
