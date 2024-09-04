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
