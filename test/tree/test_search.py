from bigtree import find_full_path

from scoringtree import bash_to_tree
from scoringtree.tree import search


class TestFindLeaves:
    def test(self):
        root = bash_to_tree("a/{b,c/d}")
        actual = sorted([node.name for node in search.find_leaves(root)])
        expected = list("bd")
        assert actual == expected

    def test_with_condition(self):
        def condition(node):
            return node.weight is not None

        root = bash_to_tree("a/{b,c/d}")
        find_full_path(root, "a/c/d").weight = 1
        actual = sorted(
            [node.name for node in search.find_leaves(root, condition=condition)]
        )
        expected = ["d"]
        assert actual == expected


class TestMatchPath:
    def test(self):
        root = bash_to_tree("a/{b,c/d}")
        assert search.match_path(find_full_path(root, "a/c/d"), "*/c/*")
        assert not search.match_path(find_full_path(root, "a/c/d"), "*a")

    def test_is_case_sensitive(self):
        root = bash_to_tree("a/{b,c/d}")
        assert not search.match_path(find_full_path(root, "a/c/d"), "*/C/*")

    def test_does_not_depend_on_the_platform_case_rules(self, monkeypatch):
        # fnmatch.fnmatch normalizes the case on Windows: the result must not follow
        import ntpath

        monkeypatch.setattr("os.path.normcase", ntpath.normcase)
        root = bash_to_tree("a/{b,c/d}")
        assert not search.match_path(find_full_path(root, "a/c/d"), "*/C/*")


class TestFindLeavesMatchPath:
    def test(self):
        root = bash_to_tree("a/{b,c/d}")
        actual = sorted(
            [node.name for node in search.find_leaves_match_path(root, "*/c/*")]
        )
        expected = ["d"]
        assert actual == expected
