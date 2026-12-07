import logging
from typing import Dict, List, Tuple, TypeVar

from bigtree import find_names

from ..errors import ValidationError
from .weightednode import WeightedNode, _check_weight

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


def _assign_all(plan: List[Tuple[WeightedNode, float]]) -> None:
    """Checks every new weight, then assigns them all: an invalid one changes nothing."""
    for node, weight in plan:
        _check_weight(weight, node.path_name)
    for node, weight in plan:
        node.weight = weight


def set_weight_by_name(tree: T, dict_weights: Dict[str, float]) -> None:
    """Sets the weight of nodes in a tree by their name.

    Nothing is modified if an error is raised.

    Args:
        tree (T): The root of the tree.
        dict_weights (Dict[str, float]): A dictionary mapping node names to their new weights.

    Raises:
        TypeError: If a weight is not a real number.
        ValidationError: If a name matches no node of the tree, or a weight is not
            finite and strictly positive.
    """
    nodes = _nodes_by_name(tree, dict_weights)
    plan: List[Tuple[WeightedNode, float]] = []
    for name, weight in dict_weights.items():
        for node in nodes[name]:
            if node.weight is not None:
                log.warning(f"Weight of {node.path_name} is not None. Replace...")
            plan.append((node, weight))
    _assign_all(plan)


def mul_weight_by_name(tree: T, dict_weights: Dict[str, float]) -> None:
    """Multiplies the weight of nodes in a tree by a factor specified by their name.

    Nothing is modified if an error is raised.

    Args:
        tree (T): The root of the tree.
        dict_weights (Dict[str, float]): A dictionary mapping node names to multiplication factors.

    Raises:
        TypeError: If a factor is not a real number.
        ValidationError: If a name matches no node of the tree, or a resulting
            weight is not finite and strictly positive.
    """
    nodes = _nodes_by_name(tree, dict_weights)
    plan: List[Tuple[WeightedNode, float]] = []
    for name, weight in dict_weights.items():
        _check_weight(weight, name)
        for node in nodes[name]:
            if node.weight is None:
                log.warning(
                    f"Weight of {node.path_name} is None. Set instead of multiply..."
                )
                plan.append((node, weight))
            else:
                plan.append((node, node.weight * weight))
    _assign_all(plan)


def set_children_weights(node: T, dict_weights: Dict[str, float]) -> None:
    """Sets the weight of the children of a node based on a dictionary.

    Nothing is modified if an error is raised. Names which are not children of
    the node are ignored, so that one dictionary can serve several levels.

    Args:
        node (T): The parent node whose children's weights will be set.
        dict_weights (Dict[str, float]): A dictionary mapping child node names to their new weights.

    Raises:
        TypeError: If a weight is not a real number.
        ValidationError: If a child of the node has no entry in the dictionary, or a
            weight is not finite and strictly positive.
    """
    _check_children_have_weights(node, dict_weights)
    plan: List[Tuple[WeightedNode, float]] = []
    for child in node.children:
        if child.weight is not None:
            log.warning(f"Weight of {child.path_name} is not None. Replace...")
        plan.append((child, dict_weights[child.name]))
    _assign_all(plan)


def mul_children_weights(node: T, dict_weights: Dict[str, float]) -> None:
    """Multiplies the weight of the children of a node based on a dictionary.

    Nothing is modified if an error is raised. Names which are not children of
    the node are ignored, so that one dictionary can serve several levels.

    Args:
        node (T): The parent node whose children's weights will be multiplied.
        dict_weights (Dict[str, float]): A dictionary mapping child node names to multiplication factors.

    Raises:
        TypeError: If a factor is not a real number.
        ValidationError: If a child of the node has no entry in the dictionary, or a
            resulting weight is not finite and strictly positive.
    """
    _check_children_have_weights(node, dict_weights)
    plan: List[Tuple[WeightedNode, float]] = []
    for child in node.children:
        factor = dict_weights[child.name]
        _check_weight(factor, child.path_name)
        if child.weight is None:
            log.warning(
                f"Weight of {child.path_name} is None. Set instead of multiply..."
            )
            plan.append((child, factor))
        else:
            plan.append((child, child.weight * factor))
    _assign_all(plan)
