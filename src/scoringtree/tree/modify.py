import logging
from typing import Dict, TypeVar

from bigtree import find_names

from .weightednode import WeightedNode

__all__ = [
    "set_weight_by_name",
    "mul_weight_by_name",
    "set_children_weight",
    "mul_children_weight",
    "set_children_weights",
    "mul_children_weights",
]

log = logging.getLogger(__name__)

T = TypeVar("T", bound=WeightedNode)


def set_weight_by_name(tree: T, dict_weights: Dict[str, float]) -> None:
    """Sets the weight of nodes in a tree by their name.

    Args:
        tree (T): The root of the tree.
        dict_weights (Dict[str, float]): A dictionary mapping node names to their new weights.
    """
    for name, weight in dict_weights.items():
        for node in find_names(tree, name):
            if node.weight is not None:
                log.warning(f"Weight of {node.path_name} is not None. Replace...")
            node.weight = weight


def mul_weight_by_name(tree: T, dict_weights: Dict[str, float]) -> None:
    """Multiplies the weight of nodes in a tree by a factor specified by their name.

    Args:
        tree (T): The root of the tree.
        dict_weights (Dict[str, float]): A dictionary mapping node names to multiplication factors.
    """
    for name, weight in dict_weights.items():
        for node in find_names(tree, name):
            if node.weight is None:
                log.warning(
                    f"Weight of {node.path_name} is None. Set instead of multiply..."
                )
                node.weight = 1
            node.weight *= weight


def set_children_weights(node: T, dict_weights: Dict[str, float]) -> None:
    """Sets the weight of the children of a node based on a dictionary.

    Args:
        node (T): The parent node whose children's weights will be set.
        dict_weights (Dict[str, float]): A dictionary mapping child node names to their new weights.
    """
    for child in node.children:
        if child.weight is not None:
            log.warning(f"Weight of {child.path_name} is not None. Replace...")
        child.weight = dict_weights[child.name]


def set_children_weight(node: T, dict_weights: Dict[str, float]) -> None:
    log.warning("'set_children_weight' will be deprecated in a future version.")
    log.warning("Use 'set_children_weights' instead.")
    set_children_weights(node, dict_weights)


def mul_children_weights(node: T, dict_weights: Dict[str, float]) -> None:
    """Multiplies the weight of the children of a node based on a dictionary.

    Args:
        node (T): The parent node whose children's weights will be multiplied.
        dict_weights (Dict[str, float]): A dictionary mapping child node names to multiplication factors.
    """
    for child in node.children:
        if child.weight is None:
            log.warning(
                f"Weight of {child.path_name} is None. Set instead of multiply..."
            )
            child.weight = 1
        child.weight *= dict_weights[child.name]


def mul_children_weight(node: T, dict_weights: Dict[str, float]) -> None:
    log.warning("'mul_children_weight' will be deprecated in a future version.")
    log.warning("Use 'mul_children_weights' instead.")
    mul_children_weights(node, dict_weights)
