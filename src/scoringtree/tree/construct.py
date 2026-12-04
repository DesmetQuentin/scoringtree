from __future__ import annotations

import logging
import os
import re
from collections import defaultdict
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple, Type, TypeVar

import pandas as pd
from bigtree import Node
from bigtree import dataframe_to_tree as bt_dataframe_to_tree
from bigtree import dataframe_to_tree_by_relation as bt_dataframe_to_tree_by_relation
from bigtree import dict_to_tree as bt_dict_to_tree
from bigtree import list_to_tree as bt_list_to_tree
from bigtree import list_to_tree_by_relation as bt_list_to_tree_by_relation
from bigtree import nested_dict_to_tree as bt_nested_dict_to_tree
from bigtree import polars_to_tree as bt_polars_to_tree
from bigtree import polars_to_tree_by_relation as bt_polars_to_tree_by_relation
from bigtree import str_to_tree as bt_str_to_tree
from bigtree.utils.assertions import assert_length_not_empty
from bigtree.utils.constants import NewickCharacter, NewickState
from braceexpand import braceexpand

from .weightednode import WeightedNode

if TYPE_CHECKING:
    import polars as pl

__all__ = [
    "str_to_tree",
    "list_to_tree",
    "list_to_tree_by_relation",
    "dict_to_tree",
    "nested_dict_to_tree",
    "dataframe_to_tree",
    "dataframe_to_tree_by_relation",
    "polars_to_tree",
    "polars_to_tree_by_relation",
    "newick_to_tree",
    "bash_to_tree",
    "file_to_tree",
    "dir_to_tree",
]

log = logging.getLogger(__name__)

T = TypeVar("T", bound=Node)


def str_to_tree(
    tree_string: str,
    tree_prefix_list: List[str] = [],
    node_type: Type[T] = WeightedNode,  # type: ignore[assignment]
):
    """Wraps bigtree's 'str_to_tree' function, with different defaults.

    --- From bigtree: Construct tree from tree string

    Examples:
        >>> from bigtree import str_to_tree
        >>> tree_str = 'a\n├── b\n│   ├── d\n│   └── e\n│       ├── g\n│       └── h\n└── c\n    └── f'
        >>> root = str_to_tree(tree_str, tree_prefix_list=["├──", "└──"])
        >>> root.show()
        a
        ├── b
        │   ├── d
        │   └── e
        │       ├── g
        │       └── h
        └── c
            └── f

    ---

    Args:
        tree_string (str): String to construct tree
        tree_prefix_list (List[str]): List of prefix to mark the end of tree branch/stem and start of node name, optional.
            If not specified, it will infer unicode characters and whitespace as prefix.
        node_type (Type[T]): node type of tree to be created, defaults to 'WeightedNode'

    Returns:
        T: The root node of the generated tree.
    """
    return bt_str_to_tree(
        tree_string,
        tree_prefix_list=tree_prefix_list,
        node_type=node_type,
    )


def list_to_tree(
    paths: List[str],
    sep: str = "/",
    duplicate_name_allowed: bool = True,
    node_type: Type[T] = WeightedNode,  # type: ignore[assignment]
) -> T:
    """Wraps bigtree's 'list_to_tree' function, with different defaults.

    --- From bigtree: Construct tree from list of path strings.

    Path should contain 'Node' name, separated by 'sep'.

    - For example: Path string "a/b" refers to Node("b") with parent Node("a").

    Path can start from root node 'name', or start with 'sep'.

    - For example: Path string can be "/a/b" or "a/b", if sep is "/".

    All paths should start from the same root node.

    - For example: Path strings should be "a/b", "a/c", "a/b/d" etc. and should not start with another root node.

    Examples:
        >>> from bigtree import list_to_tree
        >>> path_list = ["a/b", "a/c", "a/b/d", "a/b/e", "a/c/f", "a/b/e/g", "a/b/e/h"]
        >>> root = list_to_tree(path_list)
        >>> root.show()
        a
        ├── b
        │   ├── d
        │   └── e
        │       ├── g
        │       └── h
        └── c
            └── f

    ---

    Args:
        paths (List[str]): list containing path strings
        sep (str): path separator for input 'paths' and created tree, defaults to "/"
        duplicate_name_allowed (bool): indicator if nodes with duplicate 'Node' name is allowed, defaults to True
        node_type (Type[T]): node type of tree to be created, defaults to 'WeightedNode'

    Returns:
        T: The root node of the generated tree.
    """
    return bt_list_to_tree(
        paths,
        sep=sep,
        duplicate_name_allowed=duplicate_name_allowed,
        node_type=node_type,
    )


def list_to_tree_by_relation(
    relations: List[Tuple[str, str]],
    node_type: Type[T] = WeightedNode,  # type: ignore[assignment]
) -> T:
    """Wraps bigtree's 'list_to_tree_by_relation' function, with different defaults.
    The 'allow_duplicates' optional argument (present in bigtree) is disabled
    for compatibility with scoringtree.score.

    --- From bigtree: Construct tree from list of tuple containing parent-child names.

    Root node is inferred when parent is empty, or when name appears as parent but not as child.

    Since tree is created from parent-child names, only names of leaf nodes may be repeated.
    Error will be thrown if names of intermediate nodes are repeated as there will be confusion.
    This error can be ignored by setting 'allow_duplicates' to be True.

    Examples:
        >>> from bigtree import list_to_tree_by_relation
        >>> relations_list = [("a", "b"), ("a", "c"), ("b", "d"), ("b", "e"), ("c", "f"), ("e", "g"), ("e", "h")]
        >>> root = list_to_tree_by_relation(relations_list)
        >>> root.show()
        a
        ├── b
        │   ├── d
        │   └── e
        │       ├── g
        │       └── h
        └── c
            └── f

    ---

    Args:
        relations (List[Tuple[str, str]]): list containing tuple containing parent-child names
        node_type (Type[T]): node type of tree to be created, defaults to 'WeightedNode'

    Returns:
        T: The root node of the generated tree.
    """
    return bt_list_to_tree_by_relation(
        relations,
        allow_duplicates=False,
        node_type=node_type,
    )


def dict_to_tree(
    path_attrs: Dict[str, Any],
    sep: str = "/",
    duplicate_name_allowed: bool = True,
    node_type: Type[T] = WeightedNode,  # type: ignore[assignment]
) -> T:
    """Wraps bigtree's 'dict_to_tree' function, with different defaults.

    --- From bigtree: Construct tree from nested dictionary using path,
    'key': path, 'value': dict of attribute name and attribute value.

    Path should contain 'Node' name, separated by 'sep'.

    - For example: Path string "a/b" refers to Node("b") with parent Node("a").

    Path can start from root node 'name', or start with 'sep'.

    - For example: Path string can be "/a/b" or "a/b", if sep is "/".

    All paths should start from the same root node.

    - For example: Path strings should be "a/b", "a/c", "a/b/d" etc. and should not start with another root node.

    All attributes in 'path_attrs' will be added to the tree, including attributes with null values.

    Examples:
        >>> from bigtree import dict_to_tree
        >>> path_dict = {
        ...     "a": {"age": 90},
        ...     "a/b": {"age": 65},
        ...     "a/c": {"age": 60},
        ...     "a/b/d": {"age": 40},
        ...     "a/b/e": {"age": 35},
        ...     "a/c/f": {"age": 38},
        ...     "a/b/e/g": {"age": 10},
        ...     "a/b/e/h": {"age": 6},
        ... }
        >>> root = dict_to_tree(path_dict)
        >>> root.show(attr_list=["age"])
        a [age=90]
        ├── b [age=65]
        │   ├── d [age=40]
        │   └── e [age=35]
        │       ├── g [age=10]
        │       └── h [age=6]
        └── c [age=60]
            └── f [age=38]

    ---

    Args:
        path_attrs (Dict[str, Any]): dictionary containing path and node attribute information,
            key: path, value: dict of tree attribute and attribute value
        sep (str): path separator of input 'path_attrs' and created tree, defaults to "/"
        duplicate_name_allowed (bool): indicator if nodes with duplicate 'Node' name is allowed, defaults to True
        node_type (Type[T]): node type of tree to be created, defaults to 'WeightedNode'

    Returns:
        T: The root node of the generated tree.
    """
    return bt_dict_to_tree(
        path_attrs,
        sep=sep,
        duplicate_name_allowed=duplicate_name_allowed,
        node_type=node_type,
    )


def nested_dict_to_tree(
    node_attrs: Dict[str, Any],
    name_key: str = "name",
    child_key: str = "children",
    node_type: Type[T] = WeightedNode,  # type: ignore[assignment]
) -> T:
    """Wraps bigtree's 'nested_dict_to_tree' function, with different defaults.

    --- From bigtree: Construct tree from nested recursive dictionary.

    - 'key': 'name_key', 'child_key', or any attributes key.
    - 'value' of 'name_key' (str): node name.
    - 'value' of 'child_key' (List[Dict[str, Any]]): list of dict containing 'name_key' and 'child_key' (recursive).

    Examples:
        >>> from bigtree import nested_dict_to_tree
        >>> path_dict = {
        ...     "name": "a",
        ...     "age": 90,
        ...     "children": [
        ...         {"name": "b",
        ...          "age": 65,
        ...          "children": [
        ...              {"name": "d", "age": 40},
        ...              {"name": "e", "age": 35, "children": [
        ...                  {"name": "g", "age": 10},
        ...              ]},
        ...          ]},
        ...     ],
        ... }
        >>> root = nested_dict_to_tree(path_dict)
        >>> root.show(attr_list=["age"])
        a [age=90]
        └── b [age=65]
            ├── d [age=40]
            └── e [age=35]
                └── g [age=10]

    ---

    Args:
        node_attrs (Dict[str, Any]): dictionary containing node, children, and node attribute information,
            key: 'name_key' and 'child_key'
            value of 'name_key' (str): node name
            value of 'child_key' (List[Dict[str, Any]]): list of dict containing 'name_key' and 'child_key' (recursive)
        name_key (str): key of node name, value is type str
        child_key (str): key of child list, value is type list
        node_type (Type[T]): node type of tree to be created, defaults to 'WeightedNode'

    Returns:
        T: The root node of the generated tree.
    """
    return bt_nested_dict_to_tree(
        node_attrs,
        name_key=name_key,
        child_key=child_key,
        node_type=node_type,
    )


def dataframe_to_tree(
    data: pd.DataFrame,
    path_col: str = "",
    attribute_cols: List[str] = [],
    sep: str = "/",
    duplicate_name_allowed: bool = True,
    node_type: Type[T] = WeightedNode,  # type: ignore[assignment]
) -> T:
    """Wraps bigtree's 'dataframe_to_tree' function, with different defaults.

    --- From bigtree: Construct tree from pandas DataFrame using path, return root of tree.

    'path_col' and 'attribute_cols' specify columns for node path and attributes to construct tree.
    If columns are not specified, 'path_col' takes first column and all other columns are 'attribute_cols'.

    Only attributes in 'attribute_cols' with non-null values will be added to the tree.

    Path in path column can start from root node 'name', or start with 'sep'.

    - For example: Path string can be "/a/b" or "a/b", if sep is "/".

    Path in path column should contain 'Node' name, separated by 'sep'.

    - For example: Path string "a/b" refers to Node("b") with parent Node("a").

    All paths should start from the same root node.

    - For example: Path strings should be "a/b", "a/c", "a/b/d" etc. and should not start with another root node.

    Examples:
        >>> import pandas as pd
        >>> from bigtree import dataframe_to_tree
        >>> path_data = pd.DataFrame([
        ...     ["a", 90],
        ...     ["a/b", 65],
        ...     ["a/c", 60],
        ...     ["a/b/d", 40],
        ...     ["a/b/e", 35],
        ...     ["a/c/f", 38],
        ...     ["a/b/e/g", 10],
        ...     ["a/b/e/h", 6],
        ... ],
        ...     columns=["PATH", "age"]
        ... )
        >>> root = dataframe_to_tree(path_data)
        >>> root.show(attr_list=["age"])
        a [age=90]
        ├── b [age=65]
        │   ├── d [age=40]
        │   └── e [age=35]
        │       ├── g [age=10]
        │       └── h [age=6]
        └── c [age=60]
            └── f [age=38]

    ---

    Args:
        data (pd.DataFrame): data containing path and node attribute information
        path_col (str): column of data containing 'path_name' information,
            if not set, it will take the first column of data
        attribute_cols (List[str]): columns of data containing node attribute information,
            if not set, it will take all columns of data except 'path_col'
        sep (str): path separator of input 'path_col' and created tree, defaults to "/"
        duplicate_name_allowed (bool): indicator if nodes with duplicate 'Node' name is allowed, defaults to True
        node_type (Type[T]): node type of tree to be created, defaults to 'WeightedNode'

    Returns:
        T: The root node of the generated tree.
    """
    return bt_dataframe_to_tree(
        data,
        path_col=path_col,
        attribute_cols=attribute_cols,
        sep=sep,
        duplicate_name_allowed=duplicate_name_allowed,
        node_type=node_type,
    )


def dataframe_to_tree_by_relation(
    data: pd.DataFrame,
    child_col: str = "",
    parent_col: str = "",
    attribute_cols: List[str] = [],
    node_type: Type[T] = WeightedNode,  # type: ignore[assignment]
) -> T:
    """Wraps bigtree's 'dataframe_to_tree_by_relation' function, with different defaults.
    The 'allow_duplicates' optional argument (present in bigtree) is disabled
    for compatibility with scoringtree.score.

    --- From bigtree: Construct tree from pandas DataFrame using parent and child names, return root of tree.

    Root node is inferred when parent name is empty, or when name appears in parent column but not in child column.

    Since tree is created from parent-child names, only names of leaf nodes may be repeated.
    Error will be thrown if names of intermediate nodes are repeated as there will be confusion.
    This error can be ignored by setting 'allow_duplicates' to be True.

    'child_col' and 'parent_col' specify columns for child name and parent name to construct tree.
    'attribute_cols' specify columns for node attribute for child name.
    If columns are not specified, 'child_col' takes first column, 'parent_col' takes second column, and all other
    columns are 'attribute_cols'.

    Only attributes in 'attribute_cols' with non-null values will be added to the tree.

    Examples:
        >>> import pandas as pd
        >>> from bigtree import dataframe_to_tree_by_relation
        >>> relation_data = pd.DataFrame([
        ...     ["a", None, 90],
        ...     ["b", "a", 65],
        ...     ["c", "a", 60],
        ...     ["d", "b", 40],
        ...     ["e", "b", 35],
        ...     ["f", "c", 38],
        ...     ["g", "e", 10],
        ...     ["h", "e", 6],
        ... ],
        ...     columns=["child", "parent", "age"]
        ... )
        >>> root = dataframe_to_tree_by_relation(relation_data)
        >>> root.show(attr_list=["age"])
        a [age=90]
        ├── b [age=65]
        │   ├── d [age=40]
        │   └── e [age=35]
        │       ├── g [age=10]
        │       └── h [age=6]
        └── c [age=60]
            └── f [age=38]

    ---

    Args:
        data (pd.DataFrame): data containing path and node attribute information
        child_col (str): column of data containing child name information, defaults to None
            if not set, it will take the first column of data
        parent_col (str): column of data containing parent name information, defaults to None
            if not set, it will take the second column of data
        attribute_cols (List[str]): columns of data containing node attribute information,
            if not set, it will take all columns of data except 'child_col' and 'parent_col'
        node_type (Type[T]): node type of tree to be created, defaults to 'WeightedNode'

    Returns:
        T: The root node of the generated tree.
    """
    return bt_dataframe_to_tree_by_relation(
        data,
        child_col=child_col,
        parent_col=parent_col,
        attribute_cols=attribute_cols,
        allow_duplicates=False,
        node_type=node_type,
    )


def polars_to_tree(
    data: pl.DataFrame,
    path_col: str = "",
    attribute_cols: List[str] = [],
    sep: str = "/",
    duplicate_name_allowed: bool = True,
    node_type: Type[T] = WeightedNode,  # type: ignore[assignment]
) -> T:
    """Wraps bigtree's 'polars_to_tree' function, with different defaults.

    --- From bigtree: Construct tree from polars DataFrame using path, return root of tree.

    'path_col' and 'attribute_cols' specify columns for node path and attributes to construct tree.
    If columns are not specified, 'path_col' takes first column and all other columns are 'attribute_cols'.

    Only attributes in 'attribute_cols' with non-null values will be added to the tree.

    Path in path column can start from root node 'name', or start with 'sep'.

    - For example: Path string can be "/a/b" or "a/b", if sep is "/".

    Path in path column should contain 'Node' name, separated by 'sep'.

    - For example: Path string "a/b" refers to Node("b") with parent Node("a").

    All paths should start from the same root node.

    - For example: Path strings should be "a/b", "a/c", "a/b/d" etc. and should not start with another root node.

    Examples:
        >>>         >>> from bigtree import polars_to_tree
        >>> path_data = pl.DataFrame([
        ...     ["a", 90],
        ...     ["a/b", 65],
        ...     ["a/c", 60],
        ...     ["a/b/d", 40],
        ...     ["a/b/e", 35],
        ...     ["a/c/f", 38],
        ...     ["a/b/e/g", 10],
        ...     ["a/b/e/h", 6],
        ... ],
        ...     schema=["PATH", "age"]
        ... )
        >>> root = polars_to_tree(path_data)
        >>> root.show(attr_list=["age"])
        a [age=90]
        ├── b [age=65]
        │   ├── d [age=40]
        │   └── e [age=35]
        │       ├── g [age=10]
        │       └── h [age=6]
        └── c [age=60]
            └── f [age=38]

    ---

    Args:
        data (pl.DataFrame): data containing path and node attribute information
        path_col (str): column of data containing 'path_name' information,
            if not set, it will take the first column of data
        attribute_cols (List[str]): columns of data containing node attribute information,
            if not set, it will take all columns of data except 'path_col'
        sep (str): path separator of input 'path_col' and created tree, defaults to "/"
        duplicate_name_allowed (bool): indicator if nodes with duplicate 'Node' name is allowed, defaults to True
        node_type (Type[T]): node type of tree to be created, defaults to 'WeightedNode'

    Returns:
        T: The root node of the generated tree.
    """
    return bt_polars_to_tree(
        data,
        path_col=path_col,
        attribute_cols=attribute_cols,
        sep=sep,
        duplicate_name_allowed=duplicate_name_allowed,
        node_type=node_type,
    )


def polars_to_tree_by_relation(
    data: pl.DataFrame,
    child_col: str = "",
    parent_col: str = "",
    attribute_cols: List[str] = [],
    node_type: Type[T] = WeightedNode,  # type: ignore[assignment]
) -> T:
    """Wraps bigtree's 'polars_to_tree_by_relation' function, with different defaults.
    The 'allow_duplicates' optional argument (present in bigtree) is disabled
    for compatibility with scoringtree.score.

    --- From bigtree: Construct tree from polars DataFrame using parent and child names, return root of tree.

    Root node is inferred when parent name is empty, or when name appears in parent column but not in child column.

    Since tree is created from parent-child names, only names of leaf nodes may be repeated.
    Error will be thrown if names of intermediate nodes are repeated as there will be confusion.
    This error can be ignored by setting 'allow_duplicates' to be True.

    'child_col' and 'parent_col' specify columns for child name and parent name to construct tree.
    'attribute_cols' specify columns for node attribute for child name.
    If columns are not specified, 'child_col' takes first column, 'parent_col' takes second column, and all other
    columns are 'attribute_cols'.

    Only attributes in 'attribute_cols' with non-null values will be added to the tree.

    Examples:
        >>>         >>> from bigtree import polars_to_tree_by_relation
        >>> relation_data = pl.DataFrame([
        ...     ["a", None, 90],
        ...     ["b", "a", 65],
        ...     ["c", "a", 60],
        ...     ["d", "b", 40],
        ...     ["e", "b", 35],
        ...     ["f", "c", 38],
        ...     ["g", "e", 10],
        ...     ["h", "e", 6],
        ... ],
        ...     schema=["child", "parent", "age"]
        ... )
        >>> root = polars_to_tree_by_relation(relation_data)
        >>> root.show(attr_list=["age"])
        a [age=90]
        ├── b [age=65]
        │   ├── d [age=40]
        │   └── e [age=35]
        │       ├── g [age=10]
        │       └── h [age=6]
        └── c [age=60]
            └── f [age=38]

    ---

    Args:
        data (pl.DataFrame): data containing path and node attribute information
        child_col (str): column of data containing child name information, defaults to None
            if not set, it will take the first column of data
        parent_col (str): column of data containing parent name information, defaults to None
            if not set, it will take the second column of data
        attribute_cols (List[str]): columns of data containing node attribute information,
            if not set, it will take all columns of data except 'child_col' and 'parent_col'
        node_type (Type[T]): node type of tree to be created, defaults to 'WeightedNode'

    Returns:
        T: The root node of the generated tree.
    """
    return bt_polars_to_tree_by_relation(
        data,
        child_col=child_col,
        parent_col=parent_col,
        attribute_cols=attribute_cols,
        allow_duplicates=False,
        node_type=node_type,
    )


def newick_to_tree(
    tree_string: str,
    length_attr: str = "weight",
    attr_prefix: str = "&&NHX:",
    node_type: Type[T] = WeightedNode,  # type: ignore[assignment]
) -> T:
    """Redo bigtree's 'newick_to_tree' function, with slight changes to make it
       work with weights.

    --- From bigtree: Construct tree from Newick notation, return root of tree.

    In the Newick Notation (or New Hampshire Notation)

    - Tree is represented in round brackets i.e., "(child1,child2,child3)parent".
    - If there are nested trees, they will be in nested round brackets i.e., "((grandchild1)child1,(grandchild2,grandchild3)child2)parent".
    - If there is length attribute, they will be beside the name i.e., "(child1:0.5,child2:0.1)parent".
    - If there are other attributes, attributes are represented in square brackets i.e., "(child1:0.5[S:human],child2:0.1[S:human])parent[S:parent]".

    Variations supported

    - Support special characters ("[", "]", "(", ")", ":", ",") in node name, attribute name, and attribute values if
        they are enclosed in single quotes i.e., '(name:!)'.
    - If there are no node names, it will be auto-filled with convention 'nodeN' with N representing a number.

    Examples:
        >>> from bigtree import newick_to_tree
        >>> root = newick_to_tree("((d,e)b,c)a")
        >>> root.show()
        a
        ├── b
        │   ├── d
        │   └── e
        └── c

        >>> root = newick_to_tree("((d:40,e:35)b:65,c:60)a", length_attr="age")
        >>> root.show(attr_list=["age"])
        a
        ├── b [age=65]
        │   ├── d [age=40]
        │   └── e [age=35]
        └── c [age=60]

        >>> root = newick_to_tree(
        ...     "((d:40[&&NHX:species=human],e:35[&&NHX:species=human])b:65[&&NHX:species=human],c:60[&&NHX:species=human])a[&&NHX:species=human]",
        ...     length_attr="age",
        ... )
        >>> root.show(all_attrs=True)
        a [species=human]
        ├── b [age=65, species=human]
        │   ├── d [age=40, species=human]
        │   └── e [age=35, species=human]
        └── c [age=60, species=human]

    ---

    Args:
        tree_string (str): Newick notation to construct tree
        length_attr (str): attribute name to store node length, optional, defaults to 'weight'
        attr_prefix (str): prefix before all attributes, within square bracket, used to detect attributes, defaults to "&&NHX:"
        node_type (Type[T]): node type of tree to be created, defaults to 'WeightedNode'

    Returns:
        T: The root node of the generated tree.
    """
    assert_length_not_empty(tree_string, "Tree string", "tree_string")

    # Store results (for tracking)
    depth_nodes: Dict[int, List[T]] = defaultdict(list)
    unlabelled_node_counter: int = 0
    current_depth: int = 1
    tree_string_idx: int = 0

    # Store states (for assertions and checks)
    current_state: NewickState = NewickState.PARSE_STRING
    current_node: Optional[T] = None
    cumulative_string: str = ""
    cumulative_string_value: str = ""

    def _create_node(
        _new_node: Optional[T],
        _cumulative_string: str,
        _unlabelled_node_counter: int,
        _depth_nodes: Dict[int, List[T]],
        _current_depth: int,
    ) -> Tuple[T, int]:
        """Create node at checkpoint.

        Args:
            _new_node (Optional[Node]): existing node (to add length attribute), or nothing (to create a node)
            _cumulative_string (str): cumulative string, contains either node name or length attribute
            _unlabelled_node_counter (int): number of unlabelled nodes, updates and returns counter
            _depth_nodes (Dict[int, List[Node]]): list of nodes at each depth
            _current_depth (int): depth of current node or node to be created

        Returns:
            (Tuple[Node, int])
        """
        if not _new_node:
            if not _cumulative_string:
                _cumulative_string = f"node{_unlabelled_node_counter}"
                _unlabelled_node_counter += 1
            _new_node = node_type(_cumulative_string)
            assert _new_node is not None
            _depth_nodes[_current_depth].append(_new_node)
        elif _cumulative_string:
            # Check if the node type has the attribute directly
            if hasattr(_new_node, length_attr):
                setattr(
                    _new_node,
                    length_attr,
                    (
                        int(_cumulative_string)
                        if _cumulative_string.isdigit()
                        else float(_cumulative_string)
                    ),
                )
            else:
                _new_node.set_attrs(
                    {
                        length_attr: (
                            int(_cumulative_string)
                            if _cumulative_string.isdigit()
                            else float(_cumulative_string)
                        )
                    }
                )

        if len(_depth_nodes[_current_depth + 1]):
            _new_node.children = depth_nodes[_current_depth + 1]  # type: ignore
            del _depth_nodes[_current_depth + 1]
        return _new_node, _unlabelled_node_counter

    def _raise_value_error(tree_idx: int) -> None:
        """Raise value error.

        Raises:
            ValueError
        """
        raise ValueError(
            f"String not properly closed, check 'tree_string' at index {tree_idx}"
        )

    while tree_string_idx < len(tree_string):
        character = tree_string[tree_string_idx]
        if character == NewickCharacter.OPEN_BRACKET:
            # Check and/or change state
            state_title = "Node creation start"
            if current_state not in [NewickState.PARSE_STRING]:
                _raise_value_error(tree_string_idx)
            # Logic
            current_depth += 1
            if current_node:
                _raise_value_error(tree_string_idx)
            if cumulative_string:
                _raise_value_error(tree_string_idx)
            assert not cumulative_string_value, (
                f"{state_title}, should not have cumulative_string_value"
            )
            tree_string_idx += 1
            continue

        if character in [
            NewickCharacter.CLOSE_BRACKET,
            NewickCharacter.ATTR_START,
            NewickCharacter.NODE_SEP,
        ]:
            # Check and/or change state
            state_title = "Node creation end / Node attribute start"
            if current_state not in [
                NewickState.PARSE_STRING,
                NewickState.PARSE_ATTRIBUTE_NAME,
            ]:
                _raise_value_error(tree_string_idx)
            # Logic
            if character == NewickCharacter.ATTR_START:
                current_state = NewickState.PARSE_ATTRIBUTE_NAME
                if tree_string[tree_string_idx + 1 :].startswith(  # noqa: E203
                    attr_prefix
                ):
                    tree_string_idx += len(attr_prefix)
            current_node, unlabelled_node_counter = _create_node(
                current_node,
                cumulative_string,
                unlabelled_node_counter,
                depth_nodes,
                current_depth,
            )
            if character == NewickCharacter.CLOSE_BRACKET:
                current_depth -= 1
                current_node = None
            if character == NewickCharacter.NODE_SEP:
                current_node = None
            cumulative_string = ""
            assert not cumulative_string_value, (
                f"{state_title}, should not have cumulative_string_value"
            )
            tree_string_idx += 1
            continue

        if character == NewickCharacter.ATTR_END:
            # Check and/or change state
            state_title = "Node attribute end"
            if current_state not in [NewickState.PARSE_ATTRIBUTE_VALUE]:
                _raise_value_error(tree_string_idx)
            current_state = NewickState.PARSE_STRING
            # Logic
            assert current_node, f"{state_title}, should have current_node"
            current_node.set_attrs({cumulative_string: cumulative_string_value})
            cumulative_string = ""
            cumulative_string_value = ""
            tree_string_idx += 1
            continue

        if character == NewickCharacter.ATTR_KEY_VALUE:
            # Check and/or change state
            state_title = "Node attribute creation"
            if current_state not in [NewickState.PARSE_ATTRIBUTE_NAME]:
                _raise_value_error(tree_string_idx)
            current_state = NewickState.PARSE_ATTRIBUTE_VALUE
            # Logic
            assert current_node, f"{state_title}, should have current_node"
            if not cumulative_string:
                _raise_value_error(tree_string_idx)
            assert not cumulative_string_value, (
                f"{state_title}, should not have cumulative_string_value"
            )
            tree_string_idx += 1
            continue

        if character == NewickCharacter.ATTR_QUOTE:
            # Logic
            quote_end_idx = tree_string.find(
                NewickCharacter.ATTR_QUOTE, tree_string_idx + 1
            )
            if quote_end_idx == -1:
                _raise_value_error(tree_string_idx)
            if current_state in [
                NewickState.PARSE_STRING,
                NewickState.PARSE_ATTRIBUTE_NAME,
            ]:
                if cumulative_string:
                    _raise_value_error(tree_string_idx)
                cumulative_string = tree_string[
                    tree_string_idx
                    + 1 : quote_end_idx  # noqa: E203
                ]
            else:
                if cumulative_string_value:
                    _raise_value_error(tree_string_idx)
                cumulative_string_value = tree_string[
                    tree_string_idx
                    + 1 : quote_end_idx  # noqa: E203
                ]
            tree_string_idx = quote_end_idx + 1
            continue

        if character == NewickCharacter.SEP:
            # Check and/or change state
            state_title = "Node length creation / Node attribute creation"
            if current_state not in [
                NewickState.PARSE_STRING,
                NewickState.PARSE_ATTRIBUTE_VALUE,
            ]:
                _raise_value_error(tree_string_idx)
            # Logic
            if current_state == NewickState.PARSE_STRING:
                if current_node:
                    _raise_value_error(tree_string_idx)
                current_node, unlabelled_node_counter = _create_node(
                    current_node,
                    cumulative_string,
                    unlabelled_node_counter,
                    depth_nodes,
                    current_depth,
                )
                cumulative_string = ""
                assert not cumulative_string_value, (
                    f"{state_title}, should not have cumulative_string_value"
                )
                tree_string_idx += 1
                continue
            else:
                current_state = NewickState.PARSE_ATTRIBUTE_NAME
                assert current_node, f"{state_title}, should not have current_node"
                current_node.set_attrs({cumulative_string: cumulative_string_value})
                cumulative_string = ""
                cumulative_string_value = ""
                tree_string_idx += 1
                continue

        if current_state == NewickState.PARSE_ATTRIBUTE_VALUE:
            cumulative_string_value += character
        else:
            cumulative_string += character
        tree_string_idx += 1

    if current_depth != 1:
        _raise_value_error(tree_string_idx)

    # Final root node
    if len(depth_nodes[current_depth]):
        current_node = depth_nodes[current_depth][0]
    current_node, unlabelled_node_counter = _create_node(
        current_node,
        cumulative_string,
        unlabelled_node_counter,
        depth_nodes,
        current_depth,
    )
    return current_node


def bash_to_tree(
    bash_string: str,
    duplicate_name_allowed: bool = True,
    node_type: Type[T] = WeightedNode,  # type: ignore[assignment]
) -> T:
    """Creates a tree structure from a bash string employing brace expansion.

    Examples:
        >>> from scoringtree import bash_to_tree
        >>> root = bash_to_tree("a/{b/{d,e},c}")
        >>> root.show()
        a
        ├── b
        │   ├── d
        │   └── e
        └── c

    Args:
        tree_string (str): Bash string to construct tree
        duplicate_name_allowed (bool): indicator if nodes with duplicate 'Node' name is allowed, defaults to True
        node_type (Type[T]): node type of tree to be created, defaults to 'WeightedNode'
    """
    assert_length_not_empty(bash_string, "Bash string", "bash_string")
    return list_to_tree(
        list(braceexpand(bash_string)),
        sep="/",
        duplicate_name_allowed=duplicate_name_allowed,
        node_type=node_type,
    )


def _remove_comments(
    line: str, comment_char: str = "#", quote_ph: str = "__QUOTE__"
) -> str:
    """
    Removes comments from a line of text while preserving quoted sections.

    This function processes a given line of text by removing any content that follows
    a specified comment character, except when the comment character is within
    quoted text (either single or double quotes). The function handles unbalanced quotes
    and uses a placeholder to temporarily replace quoted sections during processing.

    Examples:
        >>> _remove_comments('print("Hello # world") # this is a comment')
        'print("Hello # world")'

        >>> _remove_comments('code = "example"')
        'code = "example"'

        >>> _remove_comments("Unbalanced 'quotes here")
        "Unbalanced 'quotes here"

    Args:
        line (str): The line of text to process.
        comment_char (str): The character used to denote comments. Defaults to "#".
        quote_ph (str): The placeholder string used to temporarily replace quoted sections.
                        Defaults to "__QUOTE__". This string must not be present in the input 'line'.

    Returns:
        str: The line of text with comments removed, preserving the content within quotes.

    Raises:
        ValueError: If the 'line' contains both 'comment_char' and the reserved 'quote_ph' placeholder.
    """
    if comment_char not in line:
        if quote_ph in line:
            log.warning(
                f"'line' contains the reserved placeholder 'quote_ph' = {quote_ph!r}. Using a different string is recommended."
            )
        if any([line.count("'") % 2 != 0, line.count('"') % 2 != 0]):
            logging.warning(
                "'line' contains unbalanced quotes without a comment character."
            )
        return line
    if quote_ph in line:
        raise ValueError(
            f"'line' contains the reserved placeholder 'quote_ph' = {quote_ph!r}. Please use a different string."
        )

    has_breakline_char = line.endswith("\n")
    quotes_pattern = r'(["\'])(.*?)(\1)'
    quotes = ["".join(list(quote)) for quote in re.findall(quotes_pattern, line)]
    line_with_placeholders = re.sub(quotes_pattern, quote_ph, line)
    line_before_comment = line_with_placeholders.split(comment_char, 1)[0].rstrip()

    if any(
        [
            line_before_comment.count("'") % 2 != 0,
            line_before_comment.count('"') % 2 != 0,
        ]
    ):
        logging.warning("Uncommented 'line' contains unbalanced quotes.")

    for quote in quotes:
        line_before_comment = line_before_comment.replace(quote_ph, quote, 1)

    if has_breakline_char and not line_before_comment.endswith("\n"):
        line_before_comment += "\n"

    return line_before_comment


def file_to_tree(
    file_name: str,
    tree_format: str = "bash",
    tree_format_kwargs: Dict[str, Any] = {},
    file_is_exploded: bool = True,
    file_has_comments: bool = True,
    encoding: str = "utf-8",
    comment_char: str = "#",
    quote_ph: str = "__QUOTE__",
    node_type: Type[T] = WeightedNode,  # type: ignore[assignment]
) -> T:
    """Creates a tree structure from a file.

    This function converts the chain of character contained in 'file_name'
    into a tree structure using the specified 'tree_format': "str", "newick"
    or "bash", then using the corresponding functions: 'str_to_tree',
    'newick_to_tree' or 'bash_to_tree', while forwarding the provided
    'tree_format_kwargs' to the chosen function.

    When using "newick" or "bash", the chain of characters in the file may be
    "exploded", i.e., using line breaks, tabulations, or spaces. Node names
    containing spaces must be quoted using single or double quotation marks.

    With any tree format, the file may include comments, using the specified
    'comment_char'.

    Examples:
        >>> with open("str.txt", "r") as f:
        ...     print(f.read())
        ...
        a
        ├── b
        │   ├── d   # one comment about node 'd'
        │   └── e
        │       ├── g # another comment
        │       └── h
        └── c
            └── f
        >>> root = file_to_tree(
        ...     "str.txt",
        ...     tree_format="str",
        ...     tree_format_kwargs=dict(tree_prefix_list=["├──", "└──"])
        ... )
        >>> root.show()
        a
        ├── b
        │   ├── d
        │   └── e
        │       ├── g
        │       └── h
        └── c
            └── f

        >>> with open("newick.txt", "r") as f:
        ...     print(f.read())
        ...
        (
            (
                d:40,  # one comment about node 'd'
                e:35
            )b:65,
            c:60 # another comment
        )a",
        >>> root = file_to_tree("newick.txt", tree_format="newick")
        >>> root.show()
        a
        ├── b -> 52% (weight=65)
        │   ├── d -> 53% (weight=40)
        │   └── e -> 47% (weight=35)
        └── c -> 48% (weight=60)

        >>> with open("bash.txt", "r") as f:
        ...     print(f.read())
        ...
        a/{
            b/{
                d,  # one comment about node 'd'
                e
            },
            c # another comment
        }",
        >>> root = file_to_tree("bash.txt", tree_format="bash")
        >>> root.show()
        a
        ├── b
        │   ├── d
        │   └── e
        └── c

    Args:
        file_name (str): The name of the file to read.
        tree_format (str): The format of the tree structure in the file.
        tree_format_kwargs (Dict[str, Any]): Additional keyword arguments for tree format.
        file_is_exploded (bool): Whether the file content is exploded. Defaults to True.
        file_has_comments (bool): Whether the file contains comments. Defaults to True.
        comment_char (str): The character used for comments. Defaults to "#".
        node_type (Type[T]): Node type of tree to be created. Defaults to 'WeightedNode'.

    Returns:
        T: The root node of the generated tree.

    Raises:
        ValueError: If 'tree_format' is not one of "str", "newick", "bash".
    """

    def tree_file_to_str(
        file_name: str,
        file_is_exploded: bool = True,
        file_has_comments: bool = True,
        encoding: str = "utf-8",
        comment_char: str = "#",
        quote_ph: str = "__QUOTE__",
    ) -> str:
        """Reads a file representing a tree structure and preprocesses it.

        This function opens a file, removes comments, handles quoted text
        (single or double quotes), and removes whitespace to create a clean
        representation of the tree structure.

        Args:
            file_name (str): The name of the file to read.
            file_is_exploded (bool): Whether the file content is exploded. Defaults to True.
            file_has_comments (bool): Whether the file contains comments. Defaults to True.
            comment_char (str): The character used for comments. Defaults to "#".

        Returns:
            str: A preprocessed string representation of the tree structure.
        """
        with open(file_name, "r", encoding=encoding) as file:
            if file_has_comments:
                lines = [
                    _remove_comments(line, comment_char=comment_char, quote_ph=quote_ph)
                    for line in file.readlines()
                ]
            else:
                lines = file.readlines()

        if file_is_exploded:
            content = "".join(lines)
            quoted_text_pattern = re.compile(r'(["\'])(.*?)(\1)')
            quoted_texts = quoted_text_pattern.findall(content)
            placeholder = quote_ph
            placeholder_texts = quoted_text_pattern.sub(placeholder, content)
            cleaned_text = re.sub(r"\s+", "", placeholder_texts)
            for quote, text, quote_end in quoted_texts:
                cleaned_text = cleaned_text.replace(placeholder, text, 1)
            return cleaned_text
        else:
            return "".join(lines)

    if "node_type" in tree_format_kwargs.keys():
        log.warning(
            "'node_type' must not be provided in 'tree_format_kwargs' but as an argument of the 'file_to_tree' function itself."
        )
        log.warning("'node_type' provided in 'tree_format_kwargs' is ignored.")
        tree_format_kwargs.pop("node_type")

    if tree_format == "str":
        return str_to_tree(
            tree_file_to_str(
                file_name,
                file_is_exploded=False,
                file_has_comments=file_has_comments,
                encoding=encoding,
                comment_char=comment_char,
                quote_ph=quote_ph,
            ),
            node_type=node_type,
            **tree_format_kwargs,
        )

    elif tree_format == "newick":
        return newick_to_tree(
            tree_file_to_str(
                file_name,
                file_is_exploded=file_is_exploded,
                file_has_comments=file_has_comments,
                encoding=encoding,
                comment_char=comment_char,
                quote_ph=quote_ph,
            ),
            node_type=node_type,
            **tree_format_kwargs,
        )

    elif tree_format == "bash":
        return bash_to_tree(
            tree_file_to_str(
                file_name,
                file_is_exploded=file_is_exploded,
                file_has_comments=file_has_comments,
                encoding=encoding,
                comment_char=comment_char,
                quote_ph=quote_ph,
            ),
            node_type=node_type,
            **tree_format_kwargs,
        )

    else:
        raise ValueError(
            f"Provided 'tree_format' ({tree_format}) not in {tuple(['str', 'newick', 'bash'])}."
        )


def dir_to_tree(
    root_path: str,
    duplicate_name_allowed: bool = True,
    node_type: Type[T] = WeightedNode,  # type: ignore[assignment]
) -> T:
    """Creates a tree structure from a directory structure.

    Examples:
        >>> from pathlib import Path
        >>> import scoringtree
        >>> from scoringtree import dir_to_tree
        >>> scoringtree_dir = Path(scoringtree.__file__).parent
        >>> root = dir_to_tree(scoringtree_dir)
        >>> root.show()
        scoringtree
        ├── tree
        │   └── __pycache__
        ├── utils
        │   └── __pycache__
        ├── __pycache__
        └── score
            └── __pycache__

    Args:
        root_path (str): The base directory to convert into a tree (intended to be the root).
        duplicate_name_allowed (bool): Whether to allow duplicate names in the tree. Defaults to True.
        node_type (Type[T]): Node type of tree to be created. Defaults to 'WeightedNode'.

    Returns:
        T: The root node of the generated tree.
    """

    def tree_dir_to_list(root_path: str) -> List[str]:
        """Reads a directory structure recursively and returns a list of relative paths.

        Args:
            root_path (str): The base directory to read (intended to be the root).

        Returns:
            List[str]: A list of relative paths within the directory structure.
        """
        output_dirs = []
        for root, dirs, files in os.walk(root_path):
            for dir in dirs:
                full_path = os.path.relpath(
                    os.path.join(root, dir), os.path.split(root_path)[0]
                )
                output_dirs.append(full_path)

        return output_dirs

    return list_to_tree(
        tree_dir_to_list(root_path),
        sep="/",
        duplicate_name_allowed=duplicate_name_allowed,
        node_type=node_type,
    )
