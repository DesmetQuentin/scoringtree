from scoringtree import dict_to_tree
from scoringtree.tree import analysis


class TestContribByDepth:
    def test(self):
        ref = {
            "a": {},
            "a/b": {"weight": 65},
            "a/c": {"weight": 60},
            "a/b/d": {"weight": 40},
            "a/b/e": {"weight": 35},
        }
        root = dict_to_tree(ref)
        analysis.contrib_by_depth(root)


class TestContribByChild:
    def test(self):
        ref = {
            "a": {},
            "a/b": {"weight": 65},
            "a/c": {"weight": 60},
            "a/b/d": {"weight": 40},
            "a/b/e": {"weight": 35},
        }
        root = dict_to_tree(ref)
        analysis.contrib_by_child(root)


class TestContribByName:
    def test(self):
        ref = {
            "a": {},
            "a/b": {"weight": 65},
            "a/c": {"weight": 60},
            "a/b/d": {"weight": 40},
            "a/b/e": {"weight": 35},
        }
        root = dict_to_tree(ref)
        analysis.contrib_by_name(root, name="b")


class TestContribByNames:
    def test(self):
        ref = {
            "a": {},
            "a/b": {"weight": 65},
            "a/c": {"weight": 60},
            "a/b/d": {"weight": 40},
            "a/b/e": {"weight": 35},
        }
        root = dict_to_tree(ref)
        analysis.contrib_by_names(root, names=["b", "c"])
