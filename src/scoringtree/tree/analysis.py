from typing import Dict, Sequence, TypeVar

from bigtree import find_names, get_subtree, preorder_iter

from ..utils.iterators import alongdepth_iter
from .weightednode import WeightedNode

__all__ = [
    "contrib_by_depth",
    "contrib_by_child",
    "contrib_by_name",
    "contrib_by_names",
]

T = TypeVar("T", bound=WeightedNode)


def contrib_by_depth(tree: T, *, depth: int = 2) -> Dict[str, float]:
    """Calculates the contribution of each node at a specific depth in a WeightedNode tree.

    Args:
        tree: The root of the WeightedNode tree.
        depth: The depth level at which to calculate contributions. Defaults to 2.

    Returns:
        A dictionary mapping node path names to their compound weights at the specified depth.
    """
    return {
        node.path_name: node.compound_rweight
        for node in alongdepth_iter(get_subtree(tree), depth)
    }


def contrib_by_child(tree: T) -> Dict[str, float]:
    """Calculates the contribution of each child node directly under the root of a WeightedNode tree.

    Args:
        tree: The root of the WeightedNode tree.

    Returns:
        A dictionary mapping child node path names to their compound weights.
    """
    return contrib_by_depth(tree)


def contrib_by_name(tree: T, name: str) -> float:
    """Calculates the total contribution of all nodes with the specified 'name' WeightedNode tree.

    Args:
        tree: The root of the WeightedNode tree.
        name: The name of the nodes to search for.

    Returns:
        The sum of the compound weights of all nodes matching the given name.
    """
    return sum(
        [node.compound_rweight for node in find_names(get_subtree(tree), name)],
        start=0.0,
    )


def contrib_by_names(tree: T, names: Sequence[str]) -> Dict[str, float]:
    """Calculates the contribution of nodes with specified names in a WeightedNode tree.

    Args:
        tree: The root of the WeightedNode tree.
        names: A list or tuple of node names to search for (not a single string).

    Returns:
        A dictionary mapping each name in 'names' to its total contribution (compound weight), 0.0 if no node has that name.

    Raises:
        TypeError: If 'names' is a string, which would be read as a sequence of one-letter names.
    """
    if isinstance(names, str):
        raise TypeError(
            f"'names' must be a sequence of names, not a string ({names!r}). "
            "Use 'contrib_by_name' for a single name."
        )
    result: Dict[str, float] = {k: 0.0 for k in names}
    for node in preorder_iter(get_subtree(tree)):
        if node.name in result:
            result[node.name] += node.compound_rweight
    return result
