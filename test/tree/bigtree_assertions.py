"""Assertion functions copied (except with some adjustments) from bigtree's tests."""

from scoringtree import preorder_iter


def assert_tree_structure_basenode_root(root):
    """Test tree structure (i.e., ancestors, descendants, leaves, siblings, etc.)"""
    # Test ancestors
    expected = 0
    actual = len(list(root.ancestors))
    assert actual == expected, (
        f"Node {root} should have {expected} ancestors, but it has {actual} ancestors"
    )

    # Test descendants
    expected = 7
    actual = len(list(root.descendants))
    assert actual == expected, (
        f"Node {root} should have {expected} descendants, but it has {actual} descendants"
    )

    # Test leaves
    expected = 4
    actual = len(list(root.leaves))
    assert actual == expected, (
        f"Node {root} should have {expected} leaves, but it has {actual} leaves"
    )

    # Test siblings
    expected = ()
    actual = root.siblings
    assert actual == expected, (
        f"Node {root} should have {expected} siblings, but it has {actual} siblings"
    )

    # Test left_sibling
    expected = None
    actual = root.left_sibling
    assert actual == expected, (
        f"Node {root} should have {expected} left sibling, but it has {actual} left sibling"
    )

    # Test right_sibling
    expected = None
    actual = root.right_sibling
    assert actual == expected, (
        f"Node {root} should have {expected} right sibling, but it has {actual} right sibling"
    )

    # Test node_path
    expected = 1
    actual = len(list(root.node_path))
    assert actual == expected, (
        f"Node {root} should have {expected} nodes in node path, but it has {actual} nodes"
    )

    # Test is_root
    expected = True
    actual = root.is_root
    assert actual == expected, (
        f"Node {root} is_root should be {expected}, but it is {actual}"
    )

    # Test is_leaf
    expected = False
    actual = root.is_leaf
    assert actual == expected, (
        f"Node {root} is_leaf should be {expected}, but it is {actual}"
    )

    # Test root
    expected = root
    actual = root.root
    assert actual == expected, (
        f"Node {root} root should be {expected}, but it is {actual}"
    )

    # Test depth
    expected = 1
    actual = root.depth
    assert actual == expected, (
        f"Node {root} should be nested to {expected} levels, but it has {actual} levels"
    )

    # Test max_depth
    expected = 4
    actual = root.max_depth
    assert actual == expected, (
        f"Node {root} max_depth should be {expected}, but it is {actual}"
    )

    # Test get_attr()
    expected = "a"
    actual = root.get_attr("name")
    assert actual == expected, (
        f"Node attribute should be {expected}, but it is {actual}"
    )

    expected = None
    actual = root.get_attr("something")
    assert actual == expected, (
        f"Node attribute should be {expected}, but it is {actual}"
    )


def assert_tree_structure_weightednode_root_attr(  # from bigtree's 'assert_tree_structure_basenode_root_attr'
    root,
    a=("a", 90),
    b=("b", 65),
    c=("c", 60),
    d=("d", 40),
    e=("e", 35),
    f=("f", 38),
    g=("g", 10),
    h=("h", 6),
):
    """Test tree structure with age attributes"""
    # Test describe()
    expected = {
        ("age", a[1]),
        ("data", None),
        ("name", a[0]),
        ("data_type", None),
        ("weight", None),
    }  # <- modified here
    actual = set(root.describe(exclude_prefix="_"))
    assert actual == expected, (
        f"Node description should be {expected}, but it is {actual}"
    )

    # Test age attribute
    expected_attrs = [a, b, d, e, g, h, c, f]
    for node, expected in zip(preorder_iter(root), expected_attrs):
        actual = node.get_attr("name"), node.get_attr("age")
        assert actual == expected, (
            f"Node name and age should be {expected}, but it is {actual}"
        )


def assert_tree_structure_node_root(
    root,
    a="/a",
    b="/a/b",
    c="/a/c",
    d="/a/b/d",
    e="/a/b/e",
    f="/a/c/f",
    g="/a/b/e/g",
    h="/a/b/e/h",
):
    # Test path_name
    expected_attrs = [a, b, d, e, g, h, c, f]
    for _node, expected in zip(preorder_iter(root), expected_attrs):
        actual = _node.get_attr("path_name")
        assert actual == expected, f"Node path should be {expected}, but it is {actual}"


def assert_tree_structure_phylogenetic(root):
    assert root.max_depth == 4, f"Expected max_depth 4, received {root.max_depth}"
    assert len(list(root.descendants)) == 11, (
        f"Expected 11 descendants, received {len(root.descendants)}"
    )
    assert root.node_name == "node3"
    assert [_node.node_name for _node in root.children] == ["node1", "node2"]
    assert [_node.node_name for _node in root["node1"].children] == [
        "node0",
        "ADHY",
        "ADHX",
    ]
    assert [_node.node_name for _node in root["node1"]["node0"].children] == [
        "ADH2",
        "ADH1",
    ]
    assert [_node.node_name for _node in root["node2"].children] == [
        "ADH4",
        "ADH3",
        "ADH2",
        "ADH1",
    ]


def assert_tree_structure_phylogenetic_attr(root, attrs=["B", "D", "E", "S", "length"]):
    if "B" in attrs:
        expected = [
            None,
            None,
            "100",
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        ]
        actual = [_node.get_attr("B") for _node in preorder_iter(root)]
        assert expected == actual, f"Expected B to be {expected}, received {actual}"
    if "D" in attrs:
        expected = ["N", "N", "Y", None, None, None, None, None, None, None, None, None]
        actual = [_node.get_attr("D") for _node in preorder_iter(root)]
        assert expected == actual, f"Expected D to be {expected}, received {actual}"
    if "E" in attrs:
        expected = [
            "1.1.1.1",
            "1.1.1.1",
            "1.1.1.1",
            "1.1.1.1",
            "1.1.1.1",
            "1.1.1.1",
            "1.1.1.1",
            None,
            "1.1.1.1",
            "1.1.1.1",
            "1.1.1.1",
            "1.1.1.1",
        ]
        actual = [_node.get_attr("E") for _node in preorder_iter(root)]
        assert expected == actual, f"Expected E to be {expected}, received {actual}"
    if "S" in attrs:
        expected = [
            None,
            "Metazoa",
            "Primates",
            "human",
            "human",
            "nematode",
            "insect",
            "Fungi",
            "yeast",
            "yeast",
            "yeast",
            "yeast",
        ]
        actual = [_node.get_attr("S") for _node in preorder_iter(root)]
        assert expected == actual, f"Expected S to be {expected}, received {actual}"
    if "length" in attrs:
        expected = [None, 0.1, 0.05, 0.1, 0.11, 0.1, 0.12, 0.1, 0.09, 0.13, 0.12, 0.11]
        actual = [_node.get_attr("length") for _node in preorder_iter(root)]
        assert expected == actual, (
            f"Expected length to be {expected}, received {actual}"
        )
