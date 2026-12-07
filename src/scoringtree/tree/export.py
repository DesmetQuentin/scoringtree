import math
from typing import Any, List, Optional, TypeVar

from bigtree import yield_tree

from ..errors import ValidationError
from ..utils.formatting import _format_weight
from .weightednode import WeightedNode

__all__ = ["print_tree"]

T = TypeVar("T", bound=WeightedNode)


def _isnull(value: Any) -> bool:
    """Checks whether a value is None or NaN."""
    return value is None or (isinstance(value, float) and math.isnan(value))


def print_tree(
    tree: T,
    *,
    node_name_or_path: str = "",
    max_depth: int = 0,
    all_attrs: bool = False,
    attr_list: Optional[List[str]] = None,
    attr_omit_null: bool = False,
    attr_bracket: Optional[List[str]] = None,
    weight_omit: bool = False,
    weight_omit_detail: bool = False,
    weight_signs: Optional[List[str]] = None,
    style: str = "const",
) -> None:
    """Adapted from bigtree's 'print_tree' function.

    --- From bigtree: Prints tree to console, starting from 'tree'.

    - Able to select which node to print from, resulting in a subtree, using 'node_name_or_path'
    - Able to customize for maximum depth to print, using 'max_depth'
    - Able to choose which attributes to show or show all attributes, using 'attr_name_filter' and 'all_attrs'
    - Able to omit showing of attributes if it is null, using 'attr_omit_null'
    - Able to customize open and close brackets if attributes are shown, using 'attr_bracket'
    - Able to customize style, to choose from str

    For style,

    - (str): 'ansi', 'ascii', 'const' (default), 'const_bold', 'rounded', 'double'  style

    Examples:
        **Printing tree**

        >>> from scoringtree import WeightedNode, print_tree
        >>> root = WeightedNode("a", age=90)
        >>> b = WeightedNode("b", age=65, parent=root)
        >>> c = WeightedNode("c", age=60, parent=root)
        >>> d = WeightedNode("d", age=40, parent=b)
        >>> e = WeightedNode("e", age=35, parent=b)
        >>> print_tree(root)
        a
        ├── b
        │   ├── d
        │   └── e
        └── c

        **Printing Sub-tree**

        >>> print_tree(root, node_name_or_path="b")
        b
        ├── d
        └── e

        >>> print_tree(root, max_depth=2)
        a
        ├── b
        └── c

        **Printing Attributes**

        >>> print_tree(root, attr_list=["age"])
        a [age=90]
        ├── b [age=65]
        │   ├── d [age=40]
        │   └── e [age=35]
        └── c [age=60]

        >>> print_tree(root, attr_list=["age"], attr_bracket=["*(", ")"])
        a *(age=90)
        ├── b *(age=65)
        │   ├── d *(age=40)
        │   └── e *(age=35)
        └── c *(age=60)

        **Available Styles**

        >>> print_tree(root, style="ansi")
        a
        |-- b
        |   |-- d
        |   `-- e
        `-- c

        >>> print_tree(root, style="ascii")
        a
        |-- b
        |   |-- d
        |   +-- e
        +-- c

        >>> print_tree(root, style="const")
        a
        ├── b
        │   ├── d
        │   └── e
        └── c

        >>> print_tree(root, style="const_bold")
        a
        ┣━━ b
        ┃   ┣━━ d
        ┃   ┗━━ e
        ┗━━ c

        >>> print_tree(root, style="rounded")
        a
        ├── b
        │   ├── d
        │   ╰── e
        ╰── c

        >>> print_tree(root, style="double")
        a
        ╠══ b
        ║   ╠══ d
        ║   ╚══ e
        ╚══ c

    ---

    TODO: Adapt to scoringtree

    Args:
        tree (Node): tree to print
        node_name_or_path (str): node to print from, becomes the root node of printing
        max_depth (int): maximum depth of tree to print, based on 'depth' attribute, optional
        all_attrs (bool): indicator to show all attributes, defaults to False, overrides 'attr_list' and 'attr_omit_null'
        attr_list (Iterable[str]): list of node attributes to print, optional
        attr_omit_null (bool): indicator whether to omit showing of null attributes, defaults to False
        attr_bracket (List[str]): open and close bracket for 'all_attrs' or 'attr_list'
        weight_omit (bool): indicator whether to omit showing of weights, defaults to False
        weight_omit_detail (bool): indicator whether to omit showing of original weights, defaults to False
        weight_signs (List[str]): connection, open and close signs for weights, defaults to " -> ", "(" and ")"
        style (str): style of print, defaults to "const" style
    """
    attr_list = attr_list or []
    if attr_bracket is None:
        attr_bracket = ["[", "]"]
    if weight_signs is None:
        weight_signs = [" -> ", "(", ")"]

    for pre_str, fill_str, _node in yield_tree(
        tree=tree,
        node_name_or_path=node_name_or_path,
        max_depth=max_depth,
        style=style,
    ):
        # Gets node_str (node name, attributes and weight)
        attr_str = ""
        if all_attrs or attr_list:
            if len(attr_bracket) != 2:
                raise ValidationError(
                    f"Expect open and close brackets in 'attr_bracket', received {attr_bracket}"
                )
            attr_bracket_open, attr_bracket_close = attr_bracket
            if all_attrs:
                attrs = _node.describe(
                    exclude_attributes=["name", "weight", "rweight", "data"],
                    exclude_prefix="_",
                )
                attr_str_list = [f"{k}={v}" for k, v in attrs]
            else:
                if attr_omit_null:
                    attr_str_list = [
                        f"{attr_name}={_node.get_attr(attr_name)}"
                        for attr_name in attr_list
                        if not _isnull(_node.get_attr(attr_name))
                        and attr_name not in {"weight", "rweight", "data"}
                    ]
                else:
                    attr_str_list = [
                        f"{attr_name}={_node.get_attr(attr_name)}"
                        for attr_name in attr_list
                        if hasattr(_node, attr_name)
                        and attr_name not in {"weight", "rweight", "data"}
                    ]
            attr_str = ", ".join(attr_str_list)
            if attr_str:
                attr_str = f" {attr_bracket_open}{attr_str}{attr_bracket_close}"
        if weight_omit or _node.weight is None:
            weight_str = ""
        else:
            if len(weight_signs) != 3:
                raise ValidationError(
                    f"Expect arrow, open and close brackets in 'weight_signs', received {weight_signs}"
                )
            weight_arrow, weight_open, weight_close = weight_signs
            rweight = _node.rweight
            if weight_omit_detail:
                weight_str = f"{weight_arrow}{rweight * 100:.0f}%"
            else:
                weight = _node.weight
                weight_str = (
                    f"{weight_arrow}{rweight * 100:.0f}% {weight_open}"
                    + f"weight={_format_weight(weight)}{weight_close}"
                )
        if _node.data is None:
            data_str = ""
        else:
            data_str = ", contains data"
        node_str = f"{_node.node_name}{attr_str}{weight_str}{data_str}"
        print(f"{pre_str}{fill_str}{node_str}")
