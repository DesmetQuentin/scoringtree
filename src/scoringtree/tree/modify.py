import logging
from typing import Dict, Tuple, TypeVar

from bigtree import find_names

from ..errors import ValidationError
from .weightednode import WeightedNode

__all__ = [
    "set_weight_by_name",
    "mul_weight_by_name",
    "set_children_weights",
    "mul_children_weights",
]

log = logging.getLogger(__name__)

T = TypeVar("T", bound=WeightedNode)


def _nodes_by_name(tree: T, dict_weights: Dict[str, float]) -> Dict[str, Tuple[T, ...]]:
    """Finds the nodes of every name, refusing a name that matches no node."""
    nodes = {name: tuple(find_names(tree, name)) for name in dict_weights}
    unknown = [name for name, found in nodes.items() if not found]
    if unknown:
        raise ValidationError(f"No node of the tree is named {unknown}.")
    return nodes


def _check_children_have_weights(node: T, dict_weights: Dict[str, float]) -> None:
    """Refuses a dictionary which does not cover every child of the node."""
    missing = [child.name for child in node.children if child.name not in dict_weights]
    if missing:
        raise ValidationError(
            f"No weight is given for the children {missing} of the node."
        )


def set_weight_by_name(tree: T, dict_weights: Dict[str, float]) -> None:
    """Sets the weight of nodes in a tree by their name.

    Nothing is modified if an error is raised.

    Args:
        tree (T): The root of the tree.
        dict_weights (Dict[str, float]): A dictionary mapping node names to their new weights.

    Raises:
        ValidationError: If a name matches no node of the tree.
    """
    nodes = _nodes_by_name(tree, dict_weights)
    for name, weight in dict_weights.items():
        for node in nodes[name]:
            if node.weight is not None:
                log.warning(f"Weight of {node.path_name} is not None. Replace...")
            node.weight = weight


def mul_weight_by_name(tree: T, dict_weights: Dict[str, float]) -> None:
    """Multiplies the weight of nodes in a tree by a factor specified by their name.

    Nothing is modified if an error is raised.

    Args:
        tree (T): The root of the tree.
        dict_weights (Dict[str, float]): A dictionary mapping node names to multiplication factors.

    Raises:
        ValidationError: If a name matches no node of the tree.
    """
    nodes = _nodes_by_name(tree, dict_weights)
    for name, weight in dict_weights.items():
        for node in nodes[name]:
            if node.weight is None:
                log.warning(
                    f"Weight of {node.path_name} is None. Set instead of multiply..."
                )
                node.weight = weight
            else:
                node.weight = node.weight * weight


def set_children_weights(node: T, dict_weights: Dict[str, float]) -> None:
    """Sets the weight of the children of a node based on a dictionary.

    Nothing is modified if an error is raised. Names which are not children of
    the node are ignored, so that one dictionary can serve several levels.

    Args:
        node (T): The parent node whose children's weights will be set.
        dict_weights (Dict[str, float]): A dictionary mapping child node names to their new weights.

    Raises:
        ValidationError: If a child of the node has no entry in the dictionary.
    """
    _check_children_have_weights(node, dict_weights)
    for child in node.children:
        if child.weight is not None:
            log.warning(f"Weight of {child.path_name} is not None. Replace...")
        child.weight = dict_weights[child.name]


def mul_children_weights(node: T, dict_weights: Dict[str, float]) -> None:
    """Multiplies the weight of the children of a node based on a dictionary.

    Nothing is modified if an error is raised. Names which are not children of
    the node are ignored, so that one dictionary can serve several levels.

    Args:
        node (T): The parent node whose children's weights will be multiplied.
        dict_weights (Dict[str, float]): A dictionary mapping child node names to multiplication factors.

    Raises:
        ValidationError: If a child of the node has no entry in the dictionary.
    """
    _check_children_have_weights(node, dict_weights)
    for child in node.children:
        if child.weight is None:
            log.warning(
                f"Weight of {child.path_name} is None. Set instead of multiply..."
            )
            child.weight = 1
        child.weight *= dict_weights[child.name]
