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
    df: pd.DataFrame,
    root: T,
    *,
    data_type: Optional[Union[Callable[[str], str], str]] = None,
) -> None:
    """
    Populate tree nodes with data from a DataFrame.

    Args:
        df (pd.DataFrame): DataFrame where each column corresponds to a tree node's path.
        root (WeightedNode): The root node of the tree.
        data_type (Optional[Union[Callable[[str], Any], Any]]): A callable or a value
            to set the `data_type` attribute of the nodes. If callable, it is applied
            to each column name to derive the `data_type`. If `None`, `data_type` is not set.

    Returns:
        None
    """
    for path in df.columns:
        if find_path(root, path) is None:
            log.warning(f"Column '{path}' does not correspond to any node.")
            log.warning("This column is ignored.")
            continue
        find_path(root, path).data = df[path]
        if callable(data_type):
            find_path(root, path).data_type = data_type(path)
        elif data_type is not None:
            find_path(root, path).data_type = data_type


def data_to_dataframe(
    root: T,
    *,
    fill_nan: bool = False,
    **kwargs,
) -> pd.DataFrame:
    """
    Convert tree node data to a pandas DataFrame.

    Args:
        root (WeightedNode): The root node of the tree.
        fill_nan (bool): Whether to create NaN-filled columns for nodes with no data.
        **kwargs: Additional arguments passed to `preorder_iter`.

    Returns:
        pd.DataFrame: A DataFrame where each column corresponds to a node's path,
        and the data of the node is used as the column values.
    """
    series = []
    for node in preorder_iter(root, **kwargs):
        if node.data is None:
            log.info(f"Node '{node.path_name}' does not have data.")

            if fill_nan:
                log.info("Creating column with NaNs.")
                series.append(pd.Series([], name=node.path_name))

            else:
                log.info("This node is ignored.")

            continue

        series.append(node.data.rename(node.path_name))

    return pd.concat(series, axis=1)
