import pytest
from bigtree import find_full_path

from scoringtree import ValidationError, bash_to_tree, dict_to_tree
from scoringtree.tree import modify


class TestInvalidDictionariesModifyNothing:
    @pytest.mark.parametrize(
        "function", [modify.set_weight_by_name, modify.mul_weight_by_name]
    )
    def test_unknown_name_raises_ValueError_and_modifies_nothing(self, function):
        root = bash_to_tree("a/{b,c}")
        with pytest.raises(ValueError, match="zz"):
            function(root, dict(b=2, zz=3))
        assert find_full_path(root, "a/b").weight is None

    @pytest.mark.parametrize(
        "function", [modify.set_children_weights, modify.mul_children_weights]
    )
    def test_missing_child_raises_ValueError_and_modifies_nothing(self, function):
        root = bash_to_tree("a/{b,c}")
        with pytest.raises(ValueError, match="'c'"):
            function(root, dict(b=2))
        assert find_full_path(root, "a/b").weight is None
        assert find_full_path(root, "a/c").weight is None


class TestSetWeightByName:
    def test(self):
        root = bash_to_tree("a/{b,c}")
        find_full_path(root, "a/c").weight = 2
        assert find_full_path(root, "a/b").weight is None
        assert find_full_path(root, "a/c").weight == 2
        modify.set_weight_by_name(root, dict(b=1, c=1))
        assert find_full_path(root, "a/b").weight == 1
        assert find_full_path(root, "a/c").weight == 1


class TestMulWeightByName:
    def test(self):
        path_dict = {
            "a": {},
            "a/b": {"weight": 65},
            "a/c": {},
            "a/b/d": {"weight": 40},
            "a/b/e": {"weight": 35},
        }
        root = dict_to_tree(path_dict)
        assert find_full_path(root, "a/b").weight == 65
        assert find_full_path(root, "a/c").weight is None
        assert find_full_path(root, "a/b/d").weight == 40
        modify.mul_weight_by_name(root, dict(b=1, c=2, d=2))
        assert find_full_path(root, "a/b").weight == 65
        assert find_full_path(root, "a/c").weight == 2
        assert find_full_path(root, "a/b/d").weight == 80


class TestSetChildrenWeights:
    def test(self):
        root = bash_to_tree("a/{b,c}")
        find_full_path(root, "a/c").weight = 2
        assert find_full_path(root, "a/b").weight is None
        assert find_full_path(root, "a/c").weight == 2
        modify.set_children_weights(root, dict(b=1, c=1))
        assert find_full_path(root, "a/b").weight == 1
        assert find_full_path(root, "a/c").weight == 1


class TestMulChildrenWeights:
    def test(self):
        path_dict = {
            "a": {},
            "a/b": {"weight": 65},
            "a/c": {},
            "a/b/d": {"weight": 40},
            "a/b/e": {"weight": 35},
        }
        root = dict_to_tree(path_dict)
        assert find_full_path(root, "a/b").weight == 65
        assert find_full_path(root, "a/c").weight is None
        assert find_full_path(root, "a/b/d").weight == 40
        modify.mul_children_weights(root, dict(b=2, c=2, d=2))
        assert find_full_path(root, "a/b").weight == 130
        assert find_full_path(root, "a/c").weight == 2
        assert find_full_path(root, "a/b/d").weight == 40


class TestNoPartialModification:
    """A refused weight anywhere in the dictionary leaves every weight untouched."""

    @pytest.mark.parametrize(
        "function, bad",
        [
            (modify.set_weight_by_name, -1),
            (modify.set_weight_by_name, float("nan")),
            (modify.mul_weight_by_name, -1),
            (modify.mul_weight_by_name, float("nan")),
            (modify.mul_weight_by_name, 0),
        ],
    )
    def test_by_name(self, function, bad):
        root = bash_to_tree("a/{x,y}")
        with pytest.raises(ValidationError):
            function(root, dict(x=5, y=bad))
        assert [child.weight for child in root.children] == [None, None]

    @pytest.mark.parametrize(
        "function, bad",
        [
            (modify.set_children_weights, -1),
            (modify.set_children_weights, float("inf")),
            (modify.mul_children_weights, -1),
            (modify.mul_children_weights, float("nan")),
        ],
    )
    def test_by_children(self, function, bad):
        root = bash_to_tree("a/{x,y}")
        with pytest.raises(ValidationError):
            function(root, dict(x=5, y=bad))
        assert [child.weight for child in root.children] == [None, None]

    def test_a_product_which_overflows_changes_nothing(self):
        root = bash_to_tree("a/{x,y}")
        for child in root.children:
            child.weight = 1e308
        with pytest.raises(ValidationError):
            modify.mul_weight_by_name(root, dict(x=1, y=1e10))
        assert [child.weight for child in root.children] == [1e308, 1e308]
        with pytest.raises(ValidationError):
            modify.mul_children_weights(root, dict(x=1, y=1e10))
        assert [child.weight for child in root.children] == [1e308, 1e308]

    def test_a_factor_of_the_wrong_type_changes_nothing(self):
        root = bash_to_tree("a/{x,y}")
        with pytest.raises(TypeError):
            modify.set_weight_by_name(root, dict(x=5, y="2"))
        assert [child.weight for child in root.children] == [None, None]

    def test_valid_dictionaries_still_apply_everywhere(self):
        root = bash_to_tree("a/{x,y}")
        modify.set_weight_by_name(root, dict(x=2, y=3))
        modify.mul_weight_by_name(root, dict(x=2, y=2))
        modify.mul_children_weights(root, dict(x=0.5, y=0.5))
        assert [child.weight for child in root.children] == [2, 3]


class TestMultiplicationFactorsAreNamedFactors:
    def test_by_name(self):
        root = bash_to_tree("a/{x,y}")
        modify.set_weight_by_name(root, dict(x=2, y=3))
        modify.mul_weight_by_name(root, factors=dict(x=2, y=1))
        assert [child.weight for child in root.children] == [4, 3]

    def test_by_children(self):
        root = bash_to_tree("a/{x,y}")
        modify.set_children_weights(root, dict_weights=dict(x=2, y=3))
        modify.mul_children_weights(root, factors=dict(x=2, y=1))
        assert [child.weight for child in root.children] == [4, 3]

    def test_the_old_name_is_gone_for_the_multiplications_only(self):
        root = bash_to_tree("a/{x,y}")
        with pytest.raises(TypeError):
            modify.mul_weight_by_name(root, dict_weights=dict(x=2))
        with pytest.raises(TypeError):
            modify.mul_children_weights(root, dict_weights=dict(x=2, y=2))
