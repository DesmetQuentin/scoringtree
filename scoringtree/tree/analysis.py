from typing import TypeVar, Dict, Union, List, Tuple, Optional

from bigtree import get_subtree, find_names, preorder_iter

from .weightednode import WeightedNode
from ..utils.iterators import alongdepth_iter

__all__ = [
    "contrib_by_depth",
    "contrib_by_children",
    "contrib_by_name",
    "contrib_by_names",
]

T = TypeVar("T", bound=WeightedNode)


def contrib_by_depth(tree: T, depth: int = 2) -> Dict[str, float]:
    """Calculates the contribution of each node at a specific depth in a
       WeightedNode tree.

    Args:
        tree: The root of the WeightedNode tree.
        depth: The depth level at which to calculate contributions.
               Defaults to 2.

    Returns:
        A dictionary mapping node path names to their compound weights at
        the specified depth.
    """
    return {
        node.path_name: node.compound_weight
        for node in alongdepth_iter(get_subtree(tree), depth)
    }


def contrib_by_children(tree: T) -> Dict[str, float]:
    """Calculates the contribution of each child node directly under the root
       of a WeightedNode tree.

    Args:
        tree: The root of the WeightedNode tree.

    Returns:
        A dictionary mapping child node path names to their compound weights.
    """
    return contrib_by_depth(tree)


def contrib_by_name(tree: T, name: str) -> float:
    """Calculates the total contribution of all nodes with a given name in a
       WeightedNode tree.

    Args:
        tree: The root of the WeightedNode tree.
        name: The name of the nodes to search for.

    Returns:
        The sum of the compound weights of all nodes matching the given name.
    """
    return sum(
        [node.compound_weight for node in find_names(get_subtree(tree), name)]
    )


def contrib_by_names(
    tree: T, names: Union[List[str], Tuple[str, ...]]
) -> Dict[str, Optional[float]]:
    """Calculates the contribution of nodes with specified names in a
       WeightedNode tree.

    Args:
        tree: The root of the WeightedNode tree.
        names: A list or tuple of node names to search for.

    Returns:
        A dictionary mapping each name in `names` to its total contribution
        (compound weight), or None if no nodes with that name were found.
    """
    result: Dict[str, float] = {k: 0 for k in names}
    for node in preorder_iter(get_subtree(tree)):
        if node.name in names:
            result[node.name] += node.compound_weight
    return {k: None if v == 0 else v for k, v in result.items()}
