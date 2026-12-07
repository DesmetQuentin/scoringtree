from typing import Iterator, TypeVar

from bigtree import BaseNode, preorder_iter

__all__ = ["alongdepth_iter"]

T = TypeVar("T", bound=BaseNode)


def alongdepth_iter(node: T, *, depth: int = 2) -> Iterator[T]:
    """Iterates over nodes at a specific depth in a tree using pre-order traversal.

    This function efficiently traverses a tree in pre-order and yields only
    the nodes that are located at the specified 'depth'. It leverages the
    'preorder_iter' function from 'bigtree', applying a filter to select nodes
    based on their depth.

    The depth is the one bigtree gives to nodes: absolute, counted from the root of
    the whole tree (the root has depth 1), whatever the node given. Starting from
    a node below the root, only the nodes under it with that absolute depth are
    yielded.

    Args:
        node: The node from which to traverse (the root of the tree or of a subtree).
        depth: The absolute depth at which to collect nodes. Defaults to 2.

    Yields:
        Nodes at the specified 'depth' in pre-order.

    Examples:
        >>> from scoringtree import alongdepth_iter, bash_to_tree
        >>> root = bash_to_tree("A/{B/D,C/{E,F}}")
        >>> [node.name for node in alongdepth_iter(root, depth=3)]
        ['D', 'E', 'F']
        >>> [node.name for node in alongdepth_iter(root, depth=2)]
        ['B', 'C']
        >>> subtree = root.children[1]  # node C, at depth 2
        >>> [node.name for node in alongdepth_iter(subtree, depth=3)]
        ['E', 'F']
        >>> [node.name for node in alongdepth_iter(subtree, depth=1)]
        []
    """
    yield from preorder_iter(
        node, filter_condition=lambda _node: _node.depth == depth, max_depth=depth
    )
