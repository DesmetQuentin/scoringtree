import numpy as np
import pandas as pd
import pytest
from bigtree import add_dict_to_tree_by_path, find_name, preorder_iter

from scoringtree import ValidationError, bash_to_tree
from scoringtree.tree.export import print_tree
from scoringtree.tree.weightednode import WeightedNode


class TestWeightedNode:
    def test_negative_weight_raises_ValueError(self):
        with pytest.raises(ValueError):
            WeightedNode("name", weight=-1)

    @pytest.mark.parametrize("weight", [float("nan"), float("inf"), -float("inf"), 0])
    def test_non_finite_or_null_weight_raises_ValueError(self, weight):
        with pytest.raises(ValueError, match="finite and strictly positive"):
            WeightedNode("name", weight=weight)
        node = WeightedNode("name")
        with pytest.raises(ValueError, match="finite and strictly positive"):
            node.weight = weight
        assert node.weight is None

    @pytest.mark.parametrize("weight", ["2", [1], True])
    def test_non_numeric_weight_raises_TypeError(self, weight):
        with pytest.raises(TypeError, match="real numbers"):
            WeightedNode("name", weight=weight)
        node = WeightedNode("name")
        with pytest.raises(TypeError, match="real numbers"):
            node.weight = weight

    def test_numpy_numbers_are_valid_weights(self):
        import numpy as np

        assert WeightedNode("name", weight=np.float64(2.5)).weight == 2.5
        assert WeightedNode("name", weight=np.int64(3)).weight == 3

    def test_str(self):
        node = WeightedNode("name")
        actual = str(node)
        expected = "WeightedNode(name=name)"
        assert actual == expected

    def test_str_weight(self):
        node = WeightedNode("name", weight=1)
        actual = str(node)
        expected = "WeightedNode(name=name, weight=1)"
        assert actual == expected

    def test_str_data(self):
        node = WeightedNode("name", data=[1])
        actual = str(node)
        expected = "WeightedNode(name=name), contains data"
        assert actual == expected

    def test_str_datatype(self):
        node = WeightedNode("name", data=[1], data_type="ID")
        actual = str(node)
        expected = "WeightedNode(name=name), contains ID data"
        assert actual == expected

    def test_set_negative_weight_raises_ValueError(self):
        node = WeightedNode("name")
        with pytest.raises(ValueError):
            node.weight = -1

    def test_rweight_getters(self):
        root = bash_to_tree("a/{b,c}")
        find_name(root, "b").weight = 1
        find_name(root, "c").weight = 2
        assert find_name(root, "b")._rweight == find_name(root, "b").rweight

    def test_rweight_without_all_weights_raises_ValueError(self):
        root = bash_to_tree("a/{b,c}")
        find_name(root, "b").weight = 1
        with pytest.raises(ValueError):
            root._compute_rweights()

    def test_copy(self):
        root = bash_to_tree("a/{b,c}")
        find_name(root, "b").weight = 1
        find_name(root, "c").weight = 2
        root_copy = root.copy()
        assert find_name(root_copy, "b").weight == find_name(root, "b").weight
        assert find_name(root_copy, "b").rweight == find_name(root, "b").rweight
        assert find_name(root_copy, "c").weight == find_name(root, "c").weight
        assert find_name(root_copy, "c").rweight == find_name(root, "c").rweight

    def test_compound_rweight(self):
        root = bash_to_tree("a/{b/{d,e},c}")
        find_name(root, "b").weight = 1
        find_name(root, "c").weight = 2
        find_name(root, "d").weight = 3
        find_name(root, "e").weight = 4
        assert find_name(root, "a").compound_rweight == 1
        assert find_name(root, "b").compound_rweight == find_name(root, "b").rweight
        assert find_name(root, "c").compound_rweight == find_name(root, "c").rweight
        assert (
            find_name(root, "d").compound_rweight
            == find_name(root, "b").rweight * find_name(root, "d").rweight
        )
        assert (
            find_name(root, "e").compound_rweight
            == find_name(root, "b").rweight * find_name(root, "e").rweight
        )

    def test_show(self, capture):
        node = WeightedNode("name", weight=1, data=[1], data_type="ID")
        expected = capture(print_tree, node)
        actual = capture(node.show)
        assert actual == expected

    def test_clear_data(self):
        root = bash_to_tree("a/{b,c}")
        for i, node in enumerate(preorder_iter(root)):
            node.data_type = "ID"
            node.data = [i]
        for node in preorder_iter(root):
            assert node.data_type is not None
            assert node.data is not None
        root.clear_data()
        for node in preorder_iter(root):
            assert node.data_type is None
            assert node.data is None

    def test_aggregate_children_data_with_no_child(self):
        root = bash_to_tree("a/{b,c}")
        assert find_name(root, "b").data_type is None
        assert find_name(root, "b").data is None
        find_name(root, "b").aggregate_children_data()
        assert find_name(root, "b").data_type is None
        assert find_name(root, "b").data is None

    def test_aggregate_children_data(self):
        root = bash_to_tree("a/{b,c}")
        for i, node in enumerate(root.children):
            node.data_type = "Score"
            node.data = [i]
        assert root.data_type is None
        assert root.data is None
        root.aggregate_children_data()
        assert root.data_type == "Score aggregation"
        assert root.data.tolist() == [0.5]

    def test_aggregate_children_data_with_same_base_datatypes(self):
        root = bash_to_tree("a/{b,c}")
        for i, node in enumerate(root.children):
            node.data_type = f"Score ({node.name})"
            node.data = [i]
        assert root.data_type is None
        assert root.data is None
        root.aggregate_children_data()
        assert root.data_type == "Score aggregation"
        assert root.data.tolist() == [0.5]

    def test_aggregate_children_data_with_different_datatypes(self):
        root = bash_to_tree("a/{b,c}")
        for i, node in enumerate(root.children):
            node.data_type = f"Score {node.name}"
            node.data = [i]
        assert root.data_type is None
        assert root.data is None
        root.aggregate_children_data()
        assert (
            root.data_type
            == f"Aggregation from {tuple([child.data_type for child in root.children])}"
        )
        assert root.data.tolist() == [0.5]

    def test_aggregate_children_data_with_different_indexes_raises_ValueError(self):
        root = bash_to_tree("a/{b,c}")
        root.children[0].data = pd.Series([1.0, 2.0, 3.0])
        root.children[1].data = pd.Series([1.0, 2.0])
        with pytest.raises(ValueError, match="same index"):
            root.aggregate_children_data()
        assert root.data is None

    def test_aggregate_children_data_aligns_the_same_labels_in_any_order(self):
        root = bash_to_tree("a/{b,c}")
        root.children[0].data = pd.Series([1.0, 2.0], index=["x", "y"])
        root.children[1].data = pd.Series([4.0, 2.0], index=["y", "x"])
        root.aggregate_children_data()
        pd.testing.assert_series_equal(
            root.data.sort_index(), pd.Series([1.5, 3.0], index=["x", "y"])
        )

    def test_update_parent(self):
        root_source = bash_to_tree("d/{e,f}")
        find_name(root_source, "e").weight = 1
        find_name(root_source, "f").weight = 2
        root_target = bash_to_tree("a/{b,c}")
        find_name(root_target, "b").weight = 1
        find_name(root_target, "c").weight = 2
        assert find_name(root_source, "e").rweight == 1 / 3
        assert find_name(root_source, "f").rweight == 2 / 3
        assert find_name(root_target, "b").rweight == 1 / 3
        assert find_name(root_target, "c").rweight == 2 / 3
        find_name(root_source, "f").parent = root_target
        assert find_name(root_source, "e").rweight == 1
        assert find_name(root_target, "f").rweight == 2 / 5
        assert find_name(root_target, "b").rweight == 1 / 5
        assert find_name(root_target, "c").rweight == 2 / 5

    def test_update_children(self):
        root_source = bash_to_tree("d/{e,f}")
        find_name(root_source, "e").weight = 1
        find_name(root_source, "f").weight = 2
        root_target = bash_to_tree("a/{b,c}")
        find_name(root_target, "b").weight = 1
        find_name(root_target, "c").weight = 2
        assert find_name(root_source, "e").rweight == 1 / 3
        assert find_name(root_source, "f").rweight == 2 / 3
        assert find_name(root_target, "b").rweight == 1 / 3
        assert find_name(root_target, "c").rweight == 2 / 3
        root_target.children = tuple(
            list(root_target.children) + [find_name(root_source, "f")]
        )
        assert find_name(root_source, "e").rweight == 1
        assert find_name(root_target, "f").rweight == 2 / 5
        assert find_name(root_target, "b").rweight == 1 / 5
        assert find_name(root_target, "c").rweight == 2 / 5

    def test_zero_weight_raises_ValueError(self):
        with pytest.raises(ValueError):
            WeightedNode("name", weight=0)

    def test_aggregate_children_data_without_data_raises_ValueError(self):
        root = bash_to_tree("a/{b,c}")
        with pytest.raises(ValueError):
            root.aggregate_children_data()

    def test_aggregate_children_data_without_datatype(self):
        root = bash_to_tree("a/{b,c}")
        for node in root.children:
            node.data = [1]
        root.aggregate_children_data()
        assert root.data.tolist() == [1]

    def test_weight_added_by_bigtree_helpers_is_taken_into_account(self):
        root = bash_to_tree("a/{b,c}")
        add_dict_to_tree_by_path(root, {"a/b": {"weight": 1}, "a/c": {"weight": 3}})
        assert [child.weight for child in root.children] == [1, 3]
        assert [child.rweight for child in root.children] == [0.25, 0.75]


def test_empty_data_is_renamed_clear_data():
    assert not hasattr(WeightedNode, "empty_data")
    assert callable(WeightedNode.clear_data)


class TestData:
    @pytest.mark.parametrize(
        "value",
        [
            pd.Series([1.0, 2.0]),
            np.array([1.0, 2.0]),
            [1.0, 2.0],
            (1.0, 2.0),
            range(2),
            pd.Index([1.0, 2.0]),
        ],
    )
    def test_ordered_one_dimensional_collections_are_stored_as_a_Series(self, value):
        node = WeightedNode("n", data=value)
        assert isinstance(node.data, pd.Series)
        assert len(node.data) == 2
        node.data = None
        assert node.data is None
        node.data = value
        assert isinstance(node.data, pd.Series)

    def test_a_Series_keeps_its_index(self):
        series = pd.Series([1.0, 2.0], index=["x", "y"])
        node = WeightedNode("n", data=series)
        pd.testing.assert_series_equal(node.data, series)

    @pytest.mark.parametrize(
        "value", [{1.0, 2.0}, frozenset([1.0]), {"a": 1.0}, 1, 2.5, "ab"]
    )
    def test_unordered_or_scalar_data_raises_TypeError(self, value):
        with pytest.raises(TypeError, match="ordered one-dimensional"):
            WeightedNode("n", data=value)
        node = WeightedNode("n")
        with pytest.raises(TypeError, match="ordered one-dimensional"):
            node.data = value
        assert node.data is None

    @pytest.mark.parametrize(
        "value",
        [[[1.0, 2.0], [3.0, 4.0]], np.zeros((2, 2)), np.array(1.0)],
    )
    def test_multi_dimensional_data_raises_ValidationError(self, value):
        with pytest.raises(ValidationError, match="one-dimensional"):
            WeightedNode("n", data=value)

    def test_data_survives_copy_and_is_reported_by_describe(self):
        node = WeightedNode("n", data=[1.0, 2.0])
        assert node.copy().data.tolist() == [1.0, 2.0]
        assert dict(node.describe(exclude_prefix="_"))["data"].tolist() == [1.0, 2.0]


class TestRefusedNodesLeaveNothingBehind:
    def _tree(self):
        root = WeightedNode("r")
        WeightedNode("ok", parent=root, weight=1, data=[1.0, 2.0], data_type="MB")
        return root

    @pytest.mark.parametrize(
        "kwargs, error",
        [
            (dict(weight=-1), ValidationError),
            (dict(weight=float("nan")), ValidationError),
            (dict(weight="2"), TypeError),
            (dict(data={1.0, 2.0}), TypeError),
            (dict(data=[[1.0], [2.0]]), ValidationError),
        ],
    )
    def test_refused_child_is_not_attached_to_its_parent(self, kwargs, error):
        root = self._tree()
        with pytest.raises(error):
            WeightedNode("bad", parent=root, **kwargs)
        assert [child.name for child in root.children] == ["ok"]
        root.show()  # does not crash

    def test_refused_parent_does_not_adopt_the_children(self):
        child = WeightedNode("c1")
        with pytest.raises(ValidationError):
            WeightedNode("p", children=[child], weight=0)
        assert child.parent is None

    def test_accepted_node_with_parent_and_data_works(self):
        root = self._tree()
        node = WeightedNode("n", parent=root, weight=3, data=(1.0, 2.0))
        assert node.parent is root
        assert node.rweight == 0.75
        assert node.data.tolist() == [1.0, 2.0]


class TestRelativeWeightsOfExtremeWeights:
    def test_weights_whose_sum_overflows_keep_their_proportions(self):
        root = bash_to_tree("a/{b,c}")
        for child in root.children:
            child.weight = 1e308
        assert [child.rweight for child in root.children] == [0.5, 0.5]

    def test_unequal_huge_weights(self):
        root = bash_to_tree("a/{b,c}")
        root.children[0].weight = 1.5e308
        root.children[1].weight = 0.5e308
        assert [child.rweight for child in root.children] == pytest.approx([0.75, 0.25])

    def test_tiny_weights(self):
        root = bash_to_tree("a/{b,c}")
        root.children[0].weight = 5e-324
        root.children[1].weight = 5e-324
        assert [child.rweight for child in root.children] == [0.5, 0.5]


def test_repeated_index_labels_cannot_be_aggregated():
    root = bash_to_tree("a/{b,c}")
    root.children[0].data = pd.Series([1.0, 2.0, 3.0], index=[0, 0, 1])
    root.children[1].data = pd.Series([1.0, 2.0, 3.0], index=[0, 1, 1])
    with pytest.raises(ValidationError, match="repeated labels"):
        root.aggregate_children_data()
    assert root.data is None


class TestDataIsNotSharedWithTheCaller:
    def test_editing_the_callers_series_does_not_change_the_node(self):
        series = pd.Series([1.0, 2.0])
        node = WeightedNode("n", data=series)
        series[0] = 99.0
        assert node.data.tolist() == [1.0, 2.0]

    def test_editing_the_node_does_not_change_the_callers_series(self):
        series = pd.Series([1.0, 2.0])
        node = WeightedNode("n")
        node.data = series
        node.data[0] = 99.0
        assert series.tolist() == [1.0, 2.0]

    def test_dataframe_to_data_does_not_share_the_dataframe(self):
        from scoringtree.tree import io

        root = bash_to_tree("a/x")
        frame = pd.DataFrame({"/a/x": [1.0, 2.0]})
        io.dataframe_to_data(root, frame)
        frame.loc[0, "/a/x"] = 99.0
        assert root.children[0].data.tolist() == [1.0, 2.0]


class TestRepresentation:
    def test_repr_summarizes_the_data(self):
        node = WeightedNode("a", weight=1, data=list(range(100)), data_type="MB")
        text = repr(node)
        assert "\n" not in text
        assert "data=<100 values, int64>" in text
        assert "weight=1" in text and "data_type=MB" in text

    def test_repr_without_data(self):
        assert repr(WeightedNode("a")) == (
            "WeightedNode(/a, data=None, data_type=None, weight=None)"
        )

    def test_describe_never_returns_the_private_storage(self):
        names = [name for name, _ in WeightedNode("a", weight=1, data=[1.0]).describe()]
        assert "_data" not in names and "_weight" not in names
        assert "data" in names and "weight" in names

    def test_name_is_required(self):
        with pytest.raises(TypeError):
            WeightedNode()


class TestSetAttrs:
    def test_data_given_to_set_attrs_is_kept_as_a_Series(self):
        node = WeightedNode("n")
        node.set_attrs({"data": [1.0, 2.0], "data_type": "MB", "weight": 2})
        assert node.data.tolist() == [1.0, 2.0]
        assert (node.data_type, node.weight) == ("MB", 2)

    def test_bigtree_helpers_keep_the_data(self):
        from bigtree import add_dict_to_tree_by_path

        root = bash_to_tree("a/b")
        add_dict_to_tree_by_path(
            root, {"a/b": {"data": [-1.0, -2.0], "data_type": "MB", "weight": 2}}
        )
        assert root.children[0].data.tolist() == [-1.0, -2.0]
        assert root.children[0].weight == 2

    def test_a_refused_value_changes_nothing(self):
        node = WeightedNode("n", weight=1)
        with pytest.raises(TypeError):
            node.set_attrs({"weight": 5, "data": {1.0, 2.0}})
        assert node.weight == 1 and node.data is None
        with pytest.raises(ValidationError):
            node.set_attrs({"data": [1.0], "weight": -1})
        assert node.weight == 1 and node.data is None


class TestDeletingChildren:
    def test_detached_children_get_their_relative_weights_back(self):
        root = WeightedNode("r")
        first = WeightedNode("b", parent=root, weight=1)
        WeightedNode("c", parent=root, weight=3)
        assert first.rweight == 0.25
        del root.children
        assert first.parent is None
        assert first.rweight == 1.0
        assert first.compound_rweight == 1.0
        assert root.children == ()

    def test_setting_children_still_works_after_the_deleter_was_added(self):
        root = WeightedNode("r")
        kids = [WeightedNode("b", weight=1), WeightedNode("c", weight=3)]
        root.children = kids
        assert [kid.rweight for kid in root.children] == [0.25, 0.75]


class TestDataIsCopiedWhateverItsKind:
    @pytest.mark.parametrize(
        "make",
        [np.array, list, tuple, pd.Index],
        ids=["ndarray", "list", "tuple", "Index"],
    )
    def test_editing_the_callers_object_does_not_change_the_node(self, make):
        source = make([1.0, 2.0])
        node = WeightedNode("n", data=source)
        if isinstance(source, np.ndarray):
            source[0] = 99.0
        elif isinstance(source, list):
            source[0] = 99.0
        assert node.data.tolist() == [1.0, 2.0]

    def test_ragged_data_raises_ValidationError(self):
        with pytest.raises(ValidationError, match="regular"):
            WeightedNode("n", data=[[1], [1, 2]])


class TestAggregationKeepsTheOrderOfTheFirstChild:
    def test_reversed_integer_labels(self):
        root = bash_to_tree("a/{b,c}")
        root.children[0].data = pd.Series([1.0, 2.0, 3.0], index=[2, 1, 0])
        root.children[1].data = pd.Series([3.0, 2.0, 1.0], index=[0, 1, 2])
        root.aggregate_children_data()
        assert root.data.index.tolist() == [2, 1, 0]
        assert root.data.tolist() == [1.0, 2.0, 3.0]

    def test_string_labels_keep_their_order(self):
        root = bash_to_tree("a/{b,c}")
        root.children[0].data = pd.Series([1.0, 3.0], index=["z", "y"])
        root.children[1].data = pd.Series([1.0, 3.0], index=["z", "y"])
        root.aggregate_children_data()
        assert root.data.index.tolist() == ["z", "y"]
