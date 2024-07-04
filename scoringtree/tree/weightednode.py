import logging
from typing import TypeVar, Optional, Any

from bigtree import Node, preorder_iter

from ..utils.formatting import format_weight

log = logging.getLogger(__name__)

T = TypeVar("T", bound="WeightedNode")


class WeightedNode(Node):
    """Represents a node in a tree with additional weight
       and data attributes."""

    def __init__(
        self,
        name: str = "",
        sep: str = "/",
        weight: Optional[float] = None,
        data: Any = None,
        data_type: Optional[str] = None,
        **kwargs: Any,
    ):
        """
        Initializes a WeightedNode.

        Args:
            name: The name of the node.
            sep: The separator used in path names.
            weight: The weight of the node (use the same unit among siblings).
            data: Associated data with the node.
            data_type: The type of the associated data.
            **kwargs: Additional keyword arguments
                      to pass to the parent Node class.
        """
        super().__init__(name=name, sep=sep, **kwargs)
        self._weight = weight
        self.data = data
        self.data_type = data_type

        self.__rweight: Optional[float] = None
        self._rweight_ready: bool = False

    def __str__(self):
        """Provides a string representation of the WeightedNode."""
        class_name = self.__class__.__name__
        node_dict = self.describe(exclude_prefix="_")
        node_description = ", ".join(
            f"{k}={v}" for k, v in node_dict if k not in {"weight", "data"}
        )
        if self.weight is None:
            weight_str = ""
        else:
            weight = self.weight
            weight_str = f"; weight={format_weight(weight)}"
        if self.data is None:
            data_str = ""
        else:
            data_str = ", contains data"
        return f"{class_name}({node_description}{weight_str}){data_str}"

    @property
    def weight(self) -> Optional[float]:
        """Gets the weight of the node."""
        return self._weight

    @weight.setter
    def weight(self, new_weight: float) -> None:
        """Sets the weight of the node, ensuring it's positive
           and updating related properties."""
        if new_weight <= 0:
            raise ValueError(
                f"Weights must be strictly positive. Provided {new_weight} " +
                f"for node {self.path_name}."
            )
        self._shut_down_siblings()
        self._weight = new_weight

    @property
    def rweight(self) -> float:
        """Gets the relative weight of the node within its sibling group."""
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

    def _update_sibling_rweights(self, user_request: bool = False) -> None:
        """Updates the relative weights of the node and its siblings."""
        if not user_request and not self.is_root:
            log.info(
                "Relative weights are not ready for the siblings of " +
                f"{self.path_name}."
            )
            log.info(
                "Have you forgot to use the `compute_rweights()` method on" +
                " the root node?"
            )
            log.info("(Re)compute sibling relative weights...")

        if len(list(self.siblings)) == 0:
            self._rweight = 1.0

        else:
            all_siblings = list(self.siblings) + [self]
            n_siblings = len(all_siblings)
            sibling_weights = [
                sibling.weight for sibling in all_siblings
                if sibling.weight is not None
            ]
            if not sibling_weights:
                for sibling in all_siblings:
                    sibling._rweight = 1 / n_siblings

            else:
                if len(sibling_weights) != n_siblings:
                    log.error(
                        "Provided both `None` and numeral weights " +
                        f"among the siblings of {self.path_name}."
                    )
                    log.error("Cannot compute relative weights.")
                    raise ValueError(
                        "Incompatible weights: `None` and numbers."
                    )

                weight_total = sum(sibling_weights)

                assert weight_total > 0
                for sibling in all_siblings:
                    assert sibling.weight is not None
                    sibling._rweight = sibling.weight / weight_total

    def compute_rweights(self) -> None:
        """Computes the relative weights for all nodes in the tree."""
        for node in preorder_iter(self):
            if not node._rweight_ready:
                node._update_sibling_rweights(user_request=True)

    @property
    def compound_weight(self) -> float:
        """Gets the compound weight of the node,
           considering its ancestors' weights."""
        compound_weight = self.rweight
        for node in self.ancestors:
            compound_weight *= node.rweight
        return compound_weight

    def show(self, **kwargs: Any) -> None:
        """Prints tree to console, takes in same keyword arguments
           as `print_tree` function."""
        from .export import print_tree

        print_tree(self, **kwargs)

    def empty_data(self) -> None:
        """Clears the data and data type for all nodes in the tree."""
        for node in preorder_iter(self):
            node.data_type = None
            node.data = None

    def aggregate_children_data(self) -> None:
        """Aggregates data from child nodes based on their weights."""
        if self.children is None:
            log.warning(
                f"{self.path_name} do not have childen. " +
                "Can't aggregate nothing. Data let unchanged."
            )
            return

        if all(
            child.data_type == self.children[0].data_type
            for child in self.children
        ):
            self.data_type = f"{self.children[0].data_type} aggregation"
        else:
            children_data_types = {
                child.name: child.data_type for child in self.children
            }
            log.warning(
                "Aggregating data with different `data_type`" +
                f" for {self.path_name}."
            )
            log.warning(f"Children data types: {children_data_types}")
            self.data_type = (
                f"Aggregation from {tuple(children_data_types.values())}"
            )

        self.data = sum(child.data * child.rweight for child in self.children)

    @Node.parent.setter  # type: ignore
    def parent(self, new_parent: T) -> None:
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

    @Node.children.setter  # type: ignore
    def children(self, new_children: T) -> None:
        """Sets the children nodes and updates related properties."""
        # Resets the relative weight status for the node's current children.
        self._shut_down_children()
        Node.children.fset(self, new_children)  # type: ignore
        # Resets the relative weight status for the node's new children.
        self._shut_down_children()

    def _shut_down_children(self) -> None:
        """Resets the relative weight status for the node's children."""
        for child in self.children:
            child._rweight_ready = False
