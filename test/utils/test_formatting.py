import pytest

from scoringtree.utils.formatting import _format_weight


@pytest.mark.parametrize(
    "weight, expected",
    [
        (3, "3"),
        (3.0, "3"),
        (3.14159, "3.14"),
        (0.0314, "0.03"),
        (0.1000002, "0.1"),
        (0, "0"),
        (0.0, "0"),
        # A weight which is not null is never shown as 0
        (0.001, "0.001"),
        (0.00123, "0.0012"),
        (1e-7, "1e-07"),
    ],
)
def test_format_weight(weight, expected):
    assert _format_weight(weight) == expected
