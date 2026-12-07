import logging
from typing import Callable, Optional, TypeVar, Union

import pandas as pd
from bigtree import find_path, preorder_iter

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
        df (pd.DataFrame): DataFrame where each column corresponds to a tree node's path.
        data_type (Optional[Union[Callable[[str], Any], Any]]): A callable or a value
            to set the `data_type` attribute of the nodes. If callable, it is applied
            to each column name to derive the `data_type`. If `None`, `data_type` is not set.

    Returns:
        None
    """
    for path in df.columns:
        if find_path(tree, path) is None:
            log.warning(f"Column '{path}' does not correspond to any node.")
            log.warning("This column is ignored.")
            continue
        find_path(tree, path).data = df[path]
        if callable(data_type):
            find_path(tree, path).data_type = data_type(path)
        elif data_type is not None:
            find_path(tree, path).data_type = data_type


def data_to_dataframe(
    tree: T,
    *,
    fill_nan: bool = False,
    **kwargs,
) -> pd.DataFrame:
    """
    Convert tree node data to a pandas DataFrame.

    Args:
        tree (WeightedNode): The root node of the tree.
        fill_nan (bool): Whether to create NaN-filled columns for nodes with no data.
        **kwargs: Additional arguments passed to `preorder_iter`.

    Returns:
        pd.DataFrame: A DataFrame where each column corresponds to a node's path,
        and the data of the node is used as the column values.
    """
    series = []
    for node in preorder_iter(tree, **kwargs):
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
