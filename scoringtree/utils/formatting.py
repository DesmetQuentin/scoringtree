__all__ = ["format_weight"]


def format_weight(value: float) -> str:
    """
    Formats a float value into a string based on its decimal precision.

    This function dynamically adjusts the number of decimal places in the
    output string depending on the magnitude of the decimal part of the input
    float.

    Args:
        value: The float value to be formatted.

    Returns:
        A string representation of the input float with appropriate decimal
        formatting.

    Examples:
        >>> format_weight(3.0)
        '3'
        >>> format_weight(3.14159)
        '3.1'
        >>> format_weight(0.0314)
        '0.03'
        >>> format_weight(0.0000002)
        '0.00'
    """

    decimal_part = value - int(value)
    if decimal_part == 0:
        return f"{int(value)}"
    elif 0 < decimal_part < 0.1:
        return f"{value:.1f}"
    elif 0.1 <= decimal_part < 0.01:
        return f"{value:.2f}"
    else:
        return f"{value:.2f}"
