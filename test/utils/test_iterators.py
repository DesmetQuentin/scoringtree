from scoringtree import bash_to_tree
from scoringtree.utils.iterators import alongdepth_iter


class TestAlongDepthIter:
    def test(self):
        root = bash_to_tree("a/{b/{d/{h,i},e/j},c/{f/k,g}}")
        actual = sorted(list(node.name for node in alongdepth_iter(root, depth=2)))
        expected = list("bc")
        assert actual == expected
        actual = sorted(list(node.name for node in alongdepth_iter(root, depth=3)))
        expected = list("defg")
        assert actual == expected
        actual = sorted(list(node.name for node in alongdepth_iter(root, depth=4)))
        expected = list("hijk")
        assert actual == expected


class TestAbsoluteDepth:
    def test_depth_is_counted_from_the_root_of_the_whole_tree(self):
        from scoringtree import alongdepth_iter, bash_to_tree

        root = bash_to_tree("A/{B/D,C/{E,F}}")
        subtree = root.children[1]
        assert [n.name for n in alongdepth_iter(subtree, depth=3)] == ["E", "F"]
        assert [n.name for n in alongdepth_iter(subtree, depth=2)] == ["C"]
        assert [n.name for n in alongdepth_iter(subtree, depth=1)] == []


class TestSignature:
    def test_depth_is_keyword_only(self):
        import pytest

        from scoringtree import alongdepth_iter, bash_to_tree

        root = bash_to_tree("A/{B,C}")
        with pytest.raises(TypeError):
            alongdepth_iter(root, 2)

    def test_it_returns_an_iterator(self):
        from collections.abc import Iterator

        from scoringtree import alongdepth_iter, bash_to_tree

        root = bash_to_tree("A/{B,C}")
        iterator = alongdepth_iter(root, depth=2)
        assert isinstance(iterator, Iterator)
        assert next(iterator).name == "B"
