"""The constructors are typed: the node class is inferred with and without node_type."""

import pytest

mypy_api = pytest.importorskip("mypy.api")

SNIPPET = """
from scoringtree import (
    WeightedNode, bash_to_tree, dict_to_tree, list_to_tree, str_to_tree,
    newick_to_tree, dir_to_tree, file_to_tree, list_to_tree_by_relation,
)

class MyNode(WeightedNode): ...

reveal_type(bash_to_tree("a/{b,c}"))
reveal_type(bash_to_tree("a/{b,c}", node_type=MyNode))
reveal_type(dict_to_tree({"a": {}}))
reveal_type(dict_to_tree({"a": {}}, node_type=MyNode))
reveal_type(list_to_tree(["a/b"]))
reveal_type(list_to_tree_by_relation([("a", "b")]))
reveal_type(list_to_tree_by_relation([("a", "b")], node_type=MyNode))
reveal_type(str_to_tree("a"))
reveal_type(newick_to_tree("(a,b)c"))
reveal_type(dir_to_tree("."))
reveal_type(file_to_tree("f.txt", node_type=MyNode))
"""


def test_node_class_is_inferred(tmp_path):
    source = tmp_path / "snippet.py"
    source.write_text(SNIPPET)
    stdout, _, _ = mypy_api.run(
        [str(source), "--cache-dir", str(tmp_path / "cache"), "--no-error-summary"]
    )
    assert "error" not in stdout, stdout
    revealed = [
        line.split('Revealed type is "')[1].rstrip('"')
        for line in stdout.splitlines()
        if "Revealed type" in line
    ]
    assert revealed == [
        "scoringtree.tree.weightednode.WeightedNode",
        "snippet.MyNode",
        "scoringtree.tree.weightednode.WeightedNode",
        "snippet.MyNode",
        "scoringtree.tree.weightednode.WeightedNode",
        "scoringtree.tree.weightednode.WeightedNode",
        "snippet.MyNode",
        "scoringtree.tree.weightednode.WeightedNode",
        "scoringtree.tree.weightednode.WeightedNode",
        "scoringtree.tree.weightednode.WeightedNode",
        "snippet.MyNode",
    ]


NAVIGATION = """
from scoringtree import bash_to_tree, compute_scores

root = bash_to_tree("a/{b,c}")
reveal_type(root.children)
reveal_type(root.parent)
reveal_type(root.children[0].parent)
reveal_type(compute_scores(root).children)
"""


def test_children_and_parent_are_typed(tmp_path):
    source = tmp_path / "navigation.py"
    source.write_text(NAVIGATION)
    stdout, _, _ = mypy_api.run(
        [str(source), "--cache-dir", str(tmp_path / "cache"), "--no-error-summary"]
    )
    assert "error" not in stdout, stdout
    revealed = [
        line.split('Revealed type is "')[1].rstrip('"')
        for line in stdout.splitlines()
        if "Revealed type" in line
    ]
    # mypy's wording of types differs between versions: check what they contain
    assert len(revealed) == 4
    for children in (revealed[0], revealed[3]):
        assert "tuple" in children and "WeightedNode" in children
    for parent in (revealed[1], revealed[2]):
        assert "WeightedNode" in parent and "None" in parent
    assert not any("Any" in line for line in revealed)


def test_metric_transform_is_a_callable_whatever_it_was_given_as(tmp_path):
    source = tmp_path / "metric.py"
    source.write_text(
        "from scoringtree import Metric\n"
        'reveal_type(Metric("X", transform="lambda x: -abs(x)").transform)\n'
        'reveal_type(Metric("X", transform=lambda x: -abs(x)).transform)\n'
    )
    stdout, _, _ = mypy_api.run(
        [str(source), "--cache-dir", str(tmp_path / "cache"), "--no-error-summary"]
    )
    assert "error" not in stdout, stdout
    revealed = [line for line in stdout.splitlines() if "Revealed type" in line]
    assert len(revealed) == 2
    assert all("str" not in line and "float" in line for line in revealed)
