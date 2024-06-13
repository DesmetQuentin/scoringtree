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
    return tuple([node for node in tree.leaves if not condition or condition(node)])


def match_path(node: T, match_pattern: str) -> bool:
    return fnmatch(node.path_name, match_pattern)


def find_leaves_match_path(tree: T, match_pattern: str) -> Tuple[T, ...]:
    return find_leaves(tree, condition=lambda node: match_path(node, match_pattern))
