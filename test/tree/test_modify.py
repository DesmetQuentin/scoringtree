import pytest
from bigtree import find_full_path

from scoringtree import bash_to_tree, dict_to_tree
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
