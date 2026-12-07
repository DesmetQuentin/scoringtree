"""Formatting helpers, used internally (nothing is public here)."""

__all__: list[str] = []


def _format_weight(value: float) -> str:
    """
    Formats a float value into a string based on its decimal precision.

    This function dynamically adjusts the number of decimal places in the
    output string depending on the magnitude of the decimal part of the input
    float.

    Args:
        value: The float value to be formatted.

    Returns:
        A string representation of the input float with appropriate decimal formatting.

    Examples:
        >>> _format_weight(3.0)
        '3'
        >>> _format_weight(3.14159)
        '3.14'
        >>> _format_weight(0.0314)
        '0.03'
        >>> _format_weight(0.1000002)
        '0.1'
        >>> _format_weight(0.001)
        '0.001'
        >>> _format_weight(0.0)
        '0'
    """
    if value != 0 and abs(value) < 0.005:
        # Two decimals would show a nonzero weight as 0
        return f"{value:.2g}"
    raw_string = f"{value:.2f}"
    if raw_string[-2:] == "00":
        return raw_string[:-3]
    elif raw_string[-1:] == "0":
        return raw_string[:-1]
    else:
        return raw_string
