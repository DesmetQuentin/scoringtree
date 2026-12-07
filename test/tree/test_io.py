import pandas as pd
from bigtree import find_path

from scoringtree import bash_to_tree
from scoringtree.tree import io


def sample_root():
    root = bash_to_tree("a/{b,c}")
    root.data = pd.Series([1, 2, 3])
    root.data_type = "A simple series"
    find_path(root, "a/b").data = pd.Series([0, 0, 0])
    find_path(root, "a/b").data_type = "A zero series"
    return root


def sample_df(mismatch=False):
    df = pd.DataFrame(
        {
            "a/b" if not mismatch else "a/d": [4, 5, 6],
            "a/c": [7, 8, 9],
        }
    )
    return df


class TestDataframeToData:
    def test_no_data_type(self):
        """Test basic data assignment to tree nodes without data_type specification."""
        root = sample_root()
        df = sample_df()

        io.dataframe_to_data(root, df)

        assert root.data.equals(pd.Series([1, 2, 3]))
        assert root.data_type == "A simple series"
        assert find_path(root, "a/b").data.equals(df["a/b"])
        assert find_path(root, "a/b").data_type == "A zero series"
        assert find_path(root, "a/c").data.equals(df["a/c"])
        assert find_path(root, "a/c").data_type is None

    def test_missing_node(self):
        """Test handling of a column with no corresponding node in the tree."""
        root = sample_root()
        df = sample_df(mismatch=True)

        io.dataframe_to_data(root, df)

        assert find_path(root, "a/b").data.equals(pd.Series([0, 0, 0]))
        assert find_path(root, "a/b").data_type == "A zero series"

    def test_with_callable_data_type(self):
        """Test setting data_type with a callable."""
        root = sample_root()
        df = sample_df()

        io.dataframe_to_data(root, df, data_type=lambda path: path[0] + path[-1])

        assert root.data_type == "A simple series"
        assert find_path(root, "a/b").data_type == "ab"
        assert find_path(root, "a/c").data_type == "ac"

    def test_with_fixed_data_type(self):
        """Test setting a fixed value for data_type."""
        root = sample_root()
        df = sample_df()

        io.dataframe_to_data(root, df, data_type="type")

        assert root.data_type == "A simple series"
        assert find_path(root, "a/b").data_type == "type"
        assert find_path(root, "a/c").data_type == "type"


class TestDataToDataframe:
    def test_assign_data(self):
        """Test that data is correctly converted to a DataFrame."""
        root = sample_root()
        df = io.data_to_dataframe(root)
        expected = pd.DataFrame(
            {
                "/a": [1, 2, 3],
                "/a/b": [0, 0, 0],
            }
        )
        pd.testing.assert_frame_equal(df, expected)

    def test_with_fill_nan(self):
        """Test that nodes without data are ignored."""
        root = sample_root()
        df = io.data_to_dataframe(root, fill_nan=True)
        expected = pd.DataFrame(
            {
                "/a": [1, 2, 3],
                "/a/b": [0, 0, 0],
                "/a/c": 3 * [float("nan")],
            }
        )
        pd.testing.assert_frame_equal(df, expected, check_dtype=False)

    def test_with_condition(self):
        """Test passing a filter condition to preorder_iter()."""
        root = sample_root()
        df = io.data_to_dataframe(root, filter_condition=lambda node: node.is_leaf)
        expected = pd.DataFrame(
            {
                "/a/b": [0, 0, 0],
            }
        )
        pd.testing.assert_frame_equal(df, expected)


class TestTreesWithoutData:
    def test_an_empty_dataframe_is_returned_when_no_node_has_data(self):
        root = bash_to_tree("a/{b,c}")
        frame = io.data_to_dataframe(root)
        assert frame.empty
        assert isinstance(frame, pd.DataFrame)

    def test_columns_of_nodes_without_data_are_floats_with_fill_nan(self):
        root = bash_to_tree("a/{b,c}")
        root.children[0].data = [1.0, 2.0]
        frame = io.data_to_dataframe(root, fill_nan=True)
        assert set(frame.dtypes) == {pd.Series([1.0]).dtype}
        assert frame["/a/c"].isna().all()
