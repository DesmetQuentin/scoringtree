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
    return {
        node.path_name: node.compound_weight
        for node in alongdepth_iter(get_subtree(tree), depth)
    }


def contrib_by_children(tree: T) -> Dict[str, float]:
    return contrib_by_depth(tree)


def contrib_by_name(tree: T, name: str) -> float:
    return sum([node.compound_weight for node in find_names(get_subtree(tree), name)])


def contrib_by_names(
    tree: T, names: Union[List[str], Tuple[str, ...]]
) -> Dict[str, Optional[float]]:
    result: Dict[str, float] = {k: 0 for k in names}
    for node in preorder_iter(get_subtree(tree)):
        if node.name in names:
            result[node.name] += node.compound_weight
    return {k: None if v == 0 else v for k, v in result.items()}
