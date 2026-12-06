from scoringtree.utils.formatting import _format_weight


class TestFormatWeight:
    def test_int(self):
        actual = _format_weight(3)
        expected = "3"
        assert actual == expected

    def test_float_no_decimals(self):
        actual = _format_weight(3.0)
        expected = "3"
        assert actual == expected

    def test_float_with_decimals(self):
        actual = _format_weight(3.14159)
        expected = "3.14"
        assert actual == expected

    def test_under_zero_float(self):
        actual = _format_weight(0.0314)
        expected = "0.03"
        assert actual == expected

    def test_nonzero_weight_is_never_shown_as_zero(self):
        assert _format_weight(0.001) == "0.001"
        assert _format_weight(0.00123) == "0.0012"
        assert _format_weight(1e-7) == "1e-07"

    def test_zero(self):
        assert _format_weight(0) == "0"
        assert _format_weight(0.0) == "0"

    def test_float_with_small_increment(self):
        actual = _format_weight(0.1000002)
        expected = "0.1"
        assert actual == expected
