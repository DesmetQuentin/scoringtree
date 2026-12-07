import pytest

from scoringtree import dict_to_tree
from scoringtree.tree import analysis

REFERENCE = {
    "a": {},
    "a/b": {"weight": 65},
    "a/c": {"weight": 60},
    "a/b/d": {"weight": 40},
    "a/b/e": {"weight": 35},
    "a/c/d": {"weight": 1},
}

# Compound weights: b 65/125, c 60/125, b/d 40/75 of b, b/e 35/75 of b, c/d 1 of c
B = 65 / 125
C = 60 / 125


@pytest.fixture
def root():
    return dict_to_tree(REFERENCE)


class TestContribByDepth:
    def test_default_depth_is_the_children(self, root):
        assert analysis.contrib_by_depth(root) == pytest.approx({"/a/b": B, "/a/c": C})

    def test_deeper_level(self, root):
        actual = analysis.contrib_by_depth(root, depth=3)
        assert actual == pytest.approx(
            {"/a/b/d": B * 40 / 75, "/a/b/e": B * 35 / 75, "/a/c/d": C}
        )

    def test_contributions_of_a_level_sum_to_1(self, root):
        assert sum(analysis.contrib_by_depth(root, depth=3).values()) == pytest.approx(
            1
        )

    def test_depth_beyond_the_tree_is_empty(self, root):
        assert analysis.contrib_by_depth(root, depth=9) == {}


class TestContribByChild:
    def test(self, root):
        assert analysis.contrib_by_child(root) == pytest.approx({"/a/b": B, "/a/c": C})


class TestContribByName:
    def test_single_node(self, root):
        assert analysis.contrib_by_name(root, "b") == pytest.approx(B)

    def test_name_found_several_times_is_summed(self, root):
        assert analysis.contrib_by_name(root, "d") == pytest.approx(B * 40 / 75 + C)

    def test_absent_name_contributes_0(self, root):
        assert analysis.contrib_by_name(root, "zz") == 0.0


class TestContribByNames:
    def test(self, root):
        actual = analysis.contrib_by_names(root, names=["b", "c"])
        assert actual == pytest.approx({"b": B, "c": C})

    def test_names_found_several_times_are_summed(self, root):
        actual = analysis.contrib_by_names(root, ["d"])
        assert actual == pytest.approx({"d": B * 40 / 75 + C})

    def test_absent_name_contributes_0_as_in_contrib_by_name(self, root):
        actual = analysis.contrib_by_names(root, ["b", "zz"])
        assert actual["zz"] == 0.0
        assert actual["zz"] == analysis.contrib_by_name(root, "zz")

    def test_a_string_is_not_a_sequence_of_names(self, root):
        with pytest.raises(TypeError, match="not a string"):
            analysis.contrib_by_names(root, "bc")

    def test_a_tuple_of_names_is_accepted(self, root):
        assert set(analysis.contrib_by_names(root, ("b", "c"))) == {"b", "c"}


class TestOnSubtrees:
    """On a subtree, keys are the real path names and shares are within the subtree."""

    @pytest.fixture
    def sub(self):
        root = dict_to_tree(
            {
                "r": {},
                "r/a": {"weight": 1},
                "r/b": {"weight": 3},
                "r/a/x": {"weight": 1},
                "r/a/y": {"weight": 3},
                "r/a/y/z": {"weight": 1},
            }
        )
        return root.children[0]

    def test_contrib_by_child_uses_real_paths(self, sub):
        assert analysis.contrib_by_child(sub) == pytest.approx(
            {"/r/a/x": 0.25, "/r/a/y": 0.75}
        )

    def test_contrib_by_depth_is_absolute_like_alongdepth_iter(self, sub):
        assert analysis.contrib_by_depth(sub, depth=3) == pytest.approx(
            {"/r/a/x": 0.25, "/r/a/y": 0.75}
        )
        assert analysis.contrib_by_depth(sub, depth=2) == pytest.approx({"/r/a": 1.0})
        assert analysis.contrib_by_depth(sub, depth=4) == pytest.approx(
            {"/r/a/y/z": 0.75}
        )
        assert analysis.contrib_by_depth(sub, depth=1) == {}

    def test_contrib_by_name_and_names_within_the_subtree(self, sub):
        assert analysis.contrib_by_name(sub, "y") == pytest.approx(0.75)
        assert analysis.contrib_by_name(sub, "b") == 0.0  # outside the subtree
        result = analysis.contrib_by_names(sub, ["x", "z", "b"])
        assert result == pytest.approx({"x": 0.25, "z": 0.75, "b": 0.0})

    def test_the_whole_tree_gives_the_same_as_before(self, sub):
        root = sub.parent
        assert analysis.contrib_by_child(root) == pytest.approx(
            {"/r/a": 0.25, "/r/b": 0.75}
        )
        assert analysis.contrib_by_depth(root, depth=3) == pytest.approx(
            {"/r/a/x": 0.0625, "/r/a/y": 0.1875}
        )
