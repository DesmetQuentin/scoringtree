from typing import TypeVar, Callable, Tuple, Optional
from fnmatch import fnmatch

from bigtree import Node

__all__ = [
    "find_leaves",
    "match_path",
    "find_leaves_match_path",
]

T = TypeVar("T", bound=Node)


def find_leaves(
    tree: T, condition: Optional[Callable[[T], bool]] = None
) -> Tuple[T, ...]:
    """Finds all leaf nodes in a tree that optionally match a given condition.

    Args:
        tree (T): The root node of the tree to search.
        condition (Callable[[T], bool], optional): A function that takes a
            node and returns True if it matches the desired condition.

    Returns:
        Tuple[T, ...]: A tuple of leaf nodes that match the condition
            (or all leaf nodes if no condition is provided).
    """
    return tuple(
        [node for node in tree.leaves if not condition or condition(node)]
    )


def match_path(node: T, match_pattern: str) -> bool:
    """Checks if a node's path name matches a given pattern.

    Args:
        node (T): The node to check.
        match_pattern (str): The pattern to match
            (supports shell-style wildcards).

    Returns:
        bool: True if the node's path name matches the pattern,
              False otherwise.
    """
    return fnmatch(node.path_name, match_pattern)


def find_leaves_match_path(tree: T, match_pattern: str) -> Tuple[T, ...]:
    """Finds all leaf nodes in a tree whose path names match a given pattern.

    Args:
        tree (T): The root node of the tree to search.
        match_pattern (str): The pattern to match
            (supports shell-style wildcards).

    Returns:
        Tuple[T, ...]:
            A tuple of leaf nodes whose path names match the pattern.
    """
    return find_leaves(
        tree, condition=lambda node: match_path(node, match_pattern)
    )
