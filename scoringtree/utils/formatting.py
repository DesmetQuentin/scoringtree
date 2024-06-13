__all__ = ["format_weight"]


def format_weight(value: float) -> str:
    # Format floats based on their decimal part
    decimal_part = value - int(value)
    if decimal_part == 0:
        return f"{int(value)}"
    elif 0 < decimal_part < 0.1:
        return f"{value:.1f}"
    elif 0.1 <= decimal_part < 0.01:
        return f"{value:.2f}"
    else:
        return f"{value:.2f}"
