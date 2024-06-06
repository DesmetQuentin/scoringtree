from typing import TypeVar, Iterable

from bigtree import BaseNode, preorder_iter

__all__ = ["alongdepth_iter"]

T = TypeVar("T", bound=BaseNode)


def alongdepth_iter(node: T, depth: int = 2) -> Iterable[T]:
    yield from preorder_iter(
        node, filter_condition=lambda _node: _node.depth == depth, max_depth=depth
    )
