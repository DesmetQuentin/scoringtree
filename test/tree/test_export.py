import io
import sys

from scoringtree import nested_dict_to_tree
from scoringtree.tree.export import *


def capture(func, *args, **kwargs):
    output = io.StringIO()
    sys.stdout = output
    func(*args, **kwargs)
    sys.stdout = sys.__stdout__
    return output.getvalue().strip()


def test_show_attrs_weight():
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


def test_show_attrs_weight_data():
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


if __name__ == "__main__":

    test_show_attrs_weight()
    test_show_attrs_weight_data()

    print("Done.")
