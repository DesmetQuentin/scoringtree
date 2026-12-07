import copy
import logging
import math
import numbers
from typing import (
    Any,
    Iterable,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    TypeVar,
    Union,
    cast,
)

import numpy as np
import pandas as pd
from bigtree import Node, preorder_iter

from ..errors import ValidationError
from ..utils.formatting import _format_weight

__all__ = ["WeightedNode"]

log = logging.getLogger(__name__)

T = TypeVar("T", bound="WeightedNode")


def _check_weight(weight: Any, path_name: str) -> None:
    """Checks that a weight is None or a finite, strictly positive real number.

    Raises:
        TypeError: If the weight is neither None nor a real number.
        ValidationError: If the weight is not finite and strictly positive.
    """
    if weight is None:
        return
    if isinstance(weight, bool) or not isinstance(weight, numbers.Real):
        raise TypeError(
            f"Weights must be real numbers. Provided {weight!r} for node {path_name}."
        )
    if not math.isfinite(weight) or weight <= 0:
        raise ValidationError(
            f"Weights must be finite and strictly positive. Provided {weight} for node {path_name}."
        )


def _same_labels(first: Any, second: Any) -> bool:
    """Checks that two indexes hold the same labels (or that neither exists)."""
    return first is second or (
        first is not None and second is not None and set(first) == set(second)
    )


def _to_series(value: Any, path: str) -> Optional[pd.Series]:
    """Turns an ordered one-dimensional collection into a Series."""
    if value is None:
        return None
    if isinstance(value, pd.Series):
        # A copy: the node must not change when the caller later edits their object
        return value.copy()
    if isinstance(value, (set, frozenset, dict, str, bytes)) or not (
        isinstance(value, (np.ndarray, list, tuple, range, pd.Index))
    ):
        raise TypeError(
            f"The data of '{path}' must be an ordered one-dimensional collection "
            f"(a Series, a numpy array, a list or a tuple), not {type(value).__name__}."
        )
    try:
        # Always a copy: the node must not change when the caller edits their array
        array = np.array(value)
    except ValueError as error:
        raise ValidationError(
            f"The data of '{path}' must be a regular one-dimensional collection of "
            f"numbers ({error})."
        ) from error
    if array.ndim != 1:
        raise ValidationError(
            f"The data of '{path}' must be one-dimensional, got {array.ndim} dimensions."
        )
    return pd.Series(array)


class WeightedNode(Node):
    """Represents a node in a tree with additional weight and data attributes.

    It extends bigtree's 'Node', and bigtree's functions (searching, exporting,
    copying, modifying...) work on it. What scoringtree adds, and supports itself:

    - 'weight': the weight of the node among its siblings, and its relative weight
      'rweight' (the share of the siblings' total) and 'compound_rweight' (the share
      of the whole tree).
    - 'data' and 'data_type': a one-dimensional Series of values, and the name of the
      metric that scores it.
    - 'aggregate_children_data', 'clear_data', 'copy' and 'show'.

    The rest comes from bigtree's 'Node' (name, parent, children, path_name, depth,
    ...) and follows bigtree's own documentation and versioning: scoringtree accepts
    the bigtree versions given in its requirements, but does not itself promise the
    stability of what bigtree provides.
    """

    def __init__(
        self,
        name: str,
        *,
        sep: str = "/",
        weight: Optional[float] = None,
        data: Optional[Union[pd.Series, np.ndarray, Sequence[Any]]] = None,
        data_type: Optional[str] = None,
        **kwargs: Any,
    ):
        """
        Initializes a WeightedNode.

        Args:
            name: The name of the node.
            sep: The separator used in path names.
            weight: The weight of the node (use the same unit among siblings).
            data: Associated data with the node: an ordered, one-dimensional
                collection (a Series, a 1-D numpy array, a list or a tuple), stored as
                a Series. Sets, dictionaries, scalars and multi-dimensional arrays
                are refused.
            data_type: The type of the associated data.
            **kwargs: Additional keyword arguments to pass to the parent Node class.

        Raises:
            TypeError: If the weight is not a real number, or the data is not an
                ordered one-dimensional collection.
            ValidationError: If the weight is not finite and strictly positive, or
                the data is multi-dimensional.
        """
        # Everything is validated and set before the node is attached to a parent or
        # given children (by 'super().__init__'): a refused node must not leave a
        # half-built one in the caller's tree.
        _check_weight(weight, name)
        series = _to_series(data, name)
        self._weight = weight
        self._data: Optional[pd.Series] = series
        self.data_type = data_type
        self.__rweight: Optional[float] = None
        self._rweight_ready: bool = False
        super().__init__(name=name, sep=sep, **kwargs)

    def __repr__(self) -> str:
        """Provides a representation which summarizes the data instead of printing it."""
        node_dict = self.describe(exclude_prefix="_", exclude_attributes=["name"])
        node_description = ", ".join(
            f"{k}={self._summary(v) if k == 'data' else v}" for k, v in node_dict
        )
        return f"{self.__class__.__name__}({self.path_name}, {node_description})"

    @staticmethod
    def _summary(data: Optional[pd.Series]) -> str:
        if data is None:
            return "None"
        return f"<{len(data)} values, {data.dtype}>"

    def __str__(self):
        """Provides a string representation of the WeightedNode."""
        class_name = self.__class__.__name__
        node_dict = self.describe(exclude_prefix="_")
        node_description = ", ".join(
            f"{k}={v}" for k, v in node_dict if k not in {"weight", "data", "data_type"}
        )
        if self.weight is None:
            weight_str = ""
        else:
            weight = self.weight
            weight_str = f", weight={_format_weight(weight)}"  # noqa E702
        if self.data is None:
            data_str = ""
        elif self.data_type is None:
            data_str = ", contains data"
        else:
            data_str = f", contains {self.data_type} data"
        return f"{class_name}({node_description}{weight_str}){data_str}"

    @property
    def weight(self) -> Optional[float]:
        """Gets the weight of the node."""
        return self._weight

    @weight.setter
    def weight(self, new_weight: Optional[float]) -> None:
        """Sets the weight of the node, ensuring it's a finite positive number and updating related properties.

        Raises:
            TypeError: If the weight is neither None nor a real number.
            ValidationError: If the weight is not finite and strictly positive.
        """
        _check_weight(new_weight, self.path_name)
        self._shut_down_siblings()
        self._weight = new_weight

    @property
    def data(self) -> Optional[pd.Series]:
        """The data of the node: a Series, or None when it has none."""
        return self._data

    @data.setter
    def data(
        self, value: Optional[Union[pd.Series, np.ndarray, Sequence[Any]]]
    ) -> None:
        self._data = _to_series(value, self.path_name)

    def describe(
        self, exclude_attributes: Iterable[str] = (), exclude_prefix: str = ""
    ) -> List[Tuple[str, Any]]:
        """Gets node information sorted by attribute name, including weight and data.

        They are stored in private attributes, which bigtree's exporters and
        copy functions skip (they exclude names starting with '_'), so they are
        reported here under their public names.

        Args:
            exclude_attributes: Names of the attributes to exclude.
            exclude_prefix: Prefix of the attributes to exclude.

        Returns:
            A list of (name, value) tuples sorted by name.
        """
        exclude_attributes = list(exclude_attributes)
        attributes = dict(super().describe(exclude_attributes, exclude_prefix))
        for name, value in (("weight", self._weight), ("data", self._data)):
            if name not in exclude_attributes and not (
                exclude_prefix and name.startswith(exclude_prefix)
            ):
                attributes[name] = value
        # The storage attributes are reported under their public names
        attributes.pop("_data", None)
        attributes.pop("_weight", None)
        return sorted(attributes.items(), key=lambda item: item[0])

    def set_attrs(self, attrs: Mapping[str, Any]) -> None:
        """Sets node attributes, as bigtree's helpers do when they build trees.

        bigtree writes straight into the instance dictionary, which would bypass
        the 'weight' property (validation and relative weights) and hide 'data'
        behind its property (the value would be lost).

        Raises:
            TypeError: If the weight is not a real number, or the data is not an
                ordered one-dimensional collection.
            ValidationError: If the weight is not finite and strictly positive, or
                the data is multi-dimensional.

        Args:
            attrs: A dictionary mapping attribute names to their values.
        """
        attrs = dict(attrs)
        # Both are checked before anything is set: an error changes nothing
        if "weight" in attrs:
            _check_weight(attrs["weight"], self.path_name)
        series = _to_series(attrs["data"], self.path_name) if "data" in attrs else None
        if "weight" in attrs:
            self.weight = attrs.pop("weight")
        if "data" in attrs:
            attrs.pop("data")
            self._data = series
        super().set_attrs(attrs)

    @property
    def rweight(self) -> float:
        """Gets the relative weight of the node within its sibling group.

        Raises:
            ValidationError: If some siblings have a weight and others have none.
        """
        if not self._rweight_ready:
            self._update_sibling_rweights()
        assert self.__rweight is not None
        return self.__rweight

    @property
    def _rweight(self) -> float:
        """Internal property for the relative weight."""
        return self.rweight

    @_rweight.setter
    def _rweight(self, new_rweight: float) -> None:
        """Internal setter for the relative weight."""
        self.__rweight = new_rweight
        self._rweight_ready = True

    def _update_sibling_rweights(self) -> None:
        """Updates the relative weights of the node and its siblings."""
        if len(list(self.siblings)) == 0:
            self._rweight = 1.0

        else:
            all_siblings = list(self.siblings) + [self]
            n_siblings = len(all_siblings)
            sibling_weights = [
                sibling.weight for sibling in all_siblings if sibling.weight is not None
            ]
            if not sibling_weights:
                for sibling in all_siblings:
                    sibling._rweight = 1 / n_siblings

            else:
                if len(sibling_weights) != n_siblings:
                    raise ValidationError(
                        "Incompatible weights: both 'None' and numbers among "
                        f"{self.path_name} and its siblings."
                    )

                # Dividing by the largest weight first keeps the sum finite, even
                # for weights close to the largest float
                largest = max(sibling_weights)
                weight_total = sum(weight / largest for weight in sibling_weights)

                assert weight_total > 0
                for sibling in all_siblings:
                    assert sibling.weight is not None
                    sibling._rweight = (sibling.weight / largest) / weight_total

    def _compute_rweights(self) -> None:
        """Computes the relative weights for all nodes in the tree."""
        for node in preorder_iter(self):
            if not node._rweight_ready:
                node._update_sibling_rweights()

    def copy(self: T) -> T:
        """Deep copies the whole tree this node belongs to, and returns the copy of this node.

        As any deep copy does, it copies everything reachable from the node, hence
        its ancestors, their other children included. The relative weights are
        computed first so that the copy keeps them.

        Raises:
            ValidationError: If some siblings have a weight and others have none.
        """
        self._compute_rweights()
        return copy.deepcopy(self)

    @property
    def compound_rweight(self) -> float:
        """Gets the compound weight of the node, considering its ancestors' weights."""
        compound_rweight = self.rweight
        for node in self.ancestors:
            compound_rweight *= node.rweight
        return compound_rweight

    def show(self, **kwargs: Any) -> None:
        """Prints tree to console, takes in same keyword arguments as 'print_tree' function."""
        from .export import print_tree

        print_tree(self, **kwargs)

    def clear_data(self) -> None:
        """Clears the data and data type of this node and all its descendants."""
        for node in preorder_iter(self):
            node.data_type = None
            node.data = None

    def aggregate_children_data(self) -> None:
        """Aggregates data from child nodes based on their weights.

        Raises:
            ValidationError: If a child has no data, if the data of the children do
                not share the same index (they would be summed into NaNs) or an index
                has repeated labels, or if some children have a weight and others
                have none.
        """
        if len(self.children) == 0:
            log.warning(
                f"{self.path_name} does not have children. Can't aggregate nothing. "
                "Data left unchanged."
            )
            return

        missing = [child.name for child in self.children if child.data is None]
        if missing:
            raise ValidationError(
                f"Can't aggregate under {self.path_name}: no data for {missing}."
            )

        # Summing series aligns them on their index: unmatched labels become NaN,
        # and repeated labels are matched in all combinations
        indexes = [getattr(child.data, "index", None) for child in self.children]
        repeated = [
            child.name
            for child, index in zip(self.children, indexes, strict=True)
            if index is not None and not index.is_unique
        ]
        if repeated:
            raise ValidationError(
                f"Can't aggregate under {self.path_name}: the index of the data of "
                f"{repeated} has repeated labels, so the values cannot be matched."
            )
        if any(not _same_labels(indexes[0], index) for index in indexes[1:]):
            raise ValidationError(
                f"Can't aggregate under {self.path_name}: the data of the children "
                "do not share the same index."
            )

        base_data_types = {
            None if child.data_type is None else child.data_type.split("(")[0].rstrip()
            for child in self.children
        }
        if base_data_types == {None}:
            self.data_type = None
        elif len(base_data_types) == 1:
            self.data_type = f"{base_data_types.pop()} aggregation"
        else:
            children_data_types = {
                child.name: child.data_type for child in self.children
            }
            log.warning(
                f"Aggregating data with different 'data_type' for {self.path_name}. "
                f"Children data types: {children_data_types}"
            )
            self.data_type = f"Aggregation from {tuple(children_data_types.values())}"

        # Same labels in any order: they are all put in the order of the first child,
        # so that the result does not depend on how pandas aligns them
        all_data = [cast(pd.Series, child.data) for child in self.children]
        order = all_data[0].index
        weighted = [
            data.reindex(order) * child.rweight
            for data, child in zip(all_data, self.children, strict=True)
        ]
        self.data = sum(weighted[1:], start=weighted[0])

    @property
    def parent(self) -> Optional["WeightedNode"]:  # type: ignore[override]
        """Gets the parent node, None for a root."""
        return Node.parent.fget(self)  # type: ignore

    @parent.setter
    def parent(self, new_parent: Optional["WeightedNode"]) -> None:
        """Sets the parent node and updates related properties."""
        # Resets the relative weight status for the node's current siblings.
        self._shut_down_siblings()
        Node.parent.fset(self, new_parent)  # type: ignore
        # Resets the relative weight status for the node's new siblings.
        self._shut_down_siblings()

    def _shut_down_siblings(self) -> None:
        """Resets the relative weight status for the node's siblings."""
        for sibling in self.siblings:
            sibling._rweight_ready = False
        self._rweight_ready = False

    @property
    def children(self) -> Tuple["WeightedNode", ...]:  # type: ignore[override]
        """Gets the children nodes, as a tuple."""
        return Node.children.fget(self)  # type: ignore

    @children.setter  # type: ignore[override]
    def children(self, new_children: Sequence["WeightedNode"]) -> None:
        """Sets the children nodes and updates related properties."""
        # Resets the relative weight status for the node's current children.
        self._shut_down_children()
        for child in new_children:
            child._shut_down_siblings()
        Node.children.fset(self, new_children)  # type: ignore
        # Resets the relative weight status for the node's new children.
        self._shut_down_children()

    @children.deleter
    def children(self) -> None:
        """Detaches all the children, and resets their relative weights."""
        detached = list(self.children)
        Node.children.fdel(self)  # type: ignore
        for child in detached:
            child._rweight_ready = False

    def _shut_down_children(self) -> None:
        """Resets the relative weight status for the node's children."""
        for child in self.children:
            child._rweight_ready = False
