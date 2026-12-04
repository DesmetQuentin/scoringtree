from typing import Iterable, TypeVar

from bigtree import BaseNode, preorder_iter

__all__ = ["alongdepth_iter"]

T = TypeVar("T", bound=BaseNode)


def alongdepth_iter(node: T, depth: int = 2) -> Iterable[T]:
    """Iterates over nodes at a specific depth in a tree using pre-order traversal.

    This function efficiently traverses a tree in pre-order and yields only
    the nodes that are located at the specified 'depth'. It leverages the
    'preorder_iter' function from 'bigtree', applying a filter to select nodes
    based on their depth.

    Args:
        node: The root node of the tree to traverse.
        depth: The depth at which to collect nodes. Defaults to 2.

    Yields:
        Nodes at the specified 'depth' in pre-order.

    Example:
        >>> from scoringtree import alongdepth_iter, bash_to_tree
        >>> root = bash_to_tree("A/{B/D,C/{E,F}}")
        >>> [node.name for node in alongdepth_iter(root, depth=3)]
        ['D', 'E', 'F']
        >>> [node.name for node in alongdepth_iter(root, depth=2)]
        ['B', 'C']
    """
    yield from preorder_iter(
        node, filter_condition=lambda _node: _node.depth == depth, max_depth=depth
    )
