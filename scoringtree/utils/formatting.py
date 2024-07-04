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
        '3.14'
        >>> format_weight(0.0314)
        '0.03'
        >>> format_weight(0.1000002)
        '0.1'
    """
    raw_string = f"{value:.2f}"
    if raw_string[-2:] == "00":
        return raw_string[:-3]
    elif raw_string[-1:] == "0":
        return raw_string[:-1]
    else:
        return raw_string
