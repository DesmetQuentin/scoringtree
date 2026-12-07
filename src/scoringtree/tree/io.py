import logging
from typing import Any, Callable, Optional, TypeVar, Union

import pandas as pd
from bigtree import find_full_path, preorder_iter

from .weightednode import WeightedNode

__all__ = [
    "data_to_dataframe",
    "dataframe_to_data",
]

log = logging.getLogger(__name__)

T = TypeVar("T", bound=WeightedNode)


def dataframe_to_data(
    tree: T,
    df: pd.DataFrame,
    *,
    data_type: Optional[Union[Callable[[str], str], str]] = None,
) -> None:
    """
    Populate tree nodes with data from a DataFrame.

    Args:
        tree (WeightedNode): The root node of the tree.
        df (pd.DataFrame): DataFrame where each column is named after the whole path of a
            node (with or without the leading separator); a column which matches no
            node is ignored with a warning.
        data_type (Optional[Union[Callable[[str], str], str]]): A callable or a string
            to set the `data_type` attribute of the nodes. If callable, it is applied
            to each column name to derive the `data_type`. If `None`, `data_type` is not set.

    Returns:
        None

    Raises:
        Exception: Whatever a callable 'data_type' raises. Nothing is assigned then.
    """
    # Every column is resolved, and every data type computed, before anything is
    # assigned: an error leaves the tree untouched
    plan = []
    for path in df.columns:
        node = _find_exact(tree, path)
        if node is None:
            log.warning(f"Column '{path}' does not correspond to any node.")
            log.warning("This column is ignored.")
            continue
        new_type = data_type(path) if callable(data_type) else data_type
        plan.append((node, df[path], new_type))
    for node, data, new_type in plan:
        node.data = data
        if new_type is not None:
            node.data_type = new_type


def _find_exact(tree: WeightedNode, path: Any) -> Optional[WeightedNode]:
    """Finds the node whose whole path is 'path' (with or without the leading separator).

    Unlike bigtree's 'find_path', the path is not matched by its end: the column
    'b' does not designate '/a/ab'.
    """
    if not isinstance(path, str):
        return None
    try:
        return find_full_path(tree, path.lstrip(tree.sep))
    except ValueError:
        return None


def data_to_dataframe(
    tree: T,
    *,
    fill_nan: bool = False,
    filter_condition: Optional[Callable[[WeightedNode], bool]] = None,
    stop_condition: Optional[Callable[[WeightedNode], bool]] = None,
    max_depth: int = 0,
) -> pd.DataFrame:
    """
    Convert tree node data to a pandas DataFrame.

    Args:
        tree (WeightedNode): The root node of the tree.
        fill_nan (bool): Whether to create NaN-filled columns for nodes with no data.
        filter_condition (Callable): Keeps only the nodes for which it returns True.
        stop_condition (Callable): Does not go below the nodes for which it returns True.
        max_depth (int): Maximum depth of the nodes to include (0 for no limit).

    Returns:
        pd.DataFrame: A DataFrame where each column corresponds to a node's path,
        and the data of the node is used as the column values.
    """
    series = []
    for node in preorder_iter(
        tree,
        filter_condition=filter_condition,
        stop_condition=stop_condition,
        max_depth=max_depth,
    ):
        if node.data is None:
            log.info(f"Node '{node.path_name}' does not have data.")

            if fill_nan:
                log.info("Creating column with NaNs.")
                series.append(pd.Series([], name=node.path_name, dtype=float))

            else:
                log.info("This node is ignored.")

            continue

        series.append(node.data.rename(node.path_name))

    if not series:
        return pd.DataFrame()
    return pd.concat(series, axis=1)
