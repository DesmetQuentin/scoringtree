from scoringtree import bash_to_tree, dict_to_tree, find_full_path
from scoringtree.tree import modify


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

    def test_duplicate_coverage(self):
        root = bash_to_tree("a/{b,c}")
        modify.set_children_weight(root, dict(b=1, c=1))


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

    def test_duplicate_coverage(self):
        root = bash_to_tree("a/{b,c}")
        modify.mul_children_weight(root, dict(b=1, c=1))
