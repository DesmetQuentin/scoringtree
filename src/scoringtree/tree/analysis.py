from typing import Dict, Sequence, TypeVar

from bigtree import find_names, preorder_iter

from ..utils.iterators import alongdepth_iter
from .weightednode import WeightedNode

__all__ = [
    "contrib_by_depth",
    "contrib_by_child",
    "contrib_by_name",
    "contrib_by_names",
]

T = TypeVar("T", bound=WeightedNode)


def _share(node: WeightedNode, tree: WeightedNode) -> float:
    """Gets the compound weight of a node within the tree (its ancestors above the tree do not count)."""
    share = 1.0
    below = False
    for step in node.node_path:
        if below:
            share *= step.rweight
        elif step is tree:
            below = True
    return share


def contrib_by_depth(tree: T, *, depth: int = 2) -> Dict[str, float]:
    """Calculates the contribution of each node at a specific depth in a WeightedNode tree.

    The depth is absolute, as for 'alongdepth_iter': the root of the whole tree has
    depth 1. The contributions are shares of 'tree', and the keys are the path names
    of the nodes in their own tree, even when 'tree' is a subtree.

    Args:
        tree: The root of the WeightedNode tree (or of a subtree).
        depth: The absolute depth level at which to calculate contributions. Defaults to 2.

    Returns:
        A dictionary mapping node path names to their compound weights at the specified depth.
    """
    return {
        node.path_name: _share(node, tree)
        for node in alongdepth_iter(tree, depth=depth)
    }


def contrib_by_child(tree: T) -> Dict[str, float]:
    """Calculates the contribution of each child node directly under a node of a WeightedNode tree.

    Args:
        tree: The root of the WeightedNode tree (or of a subtree).

    Returns:
        A dictionary mapping the path names of the children to their compound weights
        within 'tree'.
    """
    return {child.path_name: _share(child, tree) for child in tree.children}


def contrib_by_name(tree: T, name: str) -> float:
    """Calculates the total contribution of all nodes with the specified 'name' WeightedNode tree.

    Args:
        tree: The root of the WeightedNode tree (or of a subtree).
        name: The name of the nodes to search for.

    Returns:
        The sum of the compound weights, within 'tree', of all nodes matching the given name.
    """
    return sum([_share(node, tree) for node in find_names(tree, name)], start=0.0)


def contrib_by_names(tree: T, names: Sequence[str]) -> Dict[str, float]:
    """Calculates the contribution of nodes with specified names in a WeightedNode tree.

    Args:
        tree: The root of the WeightedNode tree (or of a subtree).
        names: A list or tuple of node names to search for (not a single string).

    Returns:
        A dictionary mapping each name in 'names' to its total contribution (compound weight within 'tree'), 0.0 if no node has that name.

    Raises:
        TypeError: If 'names' is a string, which would be read as a sequence of one-letter names.
    """
    if isinstance(names, str):
        raise TypeError(
            f"'names' must be a sequence of names, not a string ({names!r}). "
            "Use 'contrib_by_name' for a single name."
        )
    result: Dict[str, float] = {k: 0.0 for k in names}
    for node in preorder_iter(tree):
        if node.name in result:
            result[node.name] += _share(node, tree)
    return result
