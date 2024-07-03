from typing import Optional
import numpy as np
from pandas import Series
from scipy.stats import truncnorm

__all__ = ["random_statistics"]


def random_statistics(metric: str, sd: Optional[float], m: int = 10) -> Series:
    """Generates random statistics for a specified metric.

    Args:
        metric: The metric to generate statistics for
                (one of "MB", "CC", or "NSD").
        sd: The standard deviation to use for the random generation (optional).
        m: The number of samples to generate. Defaults to 10.

    Returns:
        A pandas Series containing the generated random statistics.

    Raises:
        ValueError: If the metric is not one of "MB", "CC", or "NSD".
    """

    if metric not in {"MB", "CC", "NSD"}:
        raise ValueError("Metric must be one of {'MB', 'CC', 'NSD'}")

    if metric == "MB":
        # Mean Bias around 0, with some spread
        if not sd:
            sd = 10
        values = np.random.normal(loc=0, scale=sd, size=m)
        # Clip values to ensure they are within the range -50 to 50
        values = np.clip(values, -50, 50)
    elif metric == "CC":
        # Correlation Coefficient around 1, truncated between -1 and 1
        lower, upper = -1, 1
        if not sd:
            sd = 0.5
        mu, sigma = 1, sd  # mean and standard deviation
        a, b = (lower - mu) / sigma, (upper - mu) / sigma
        values = truncnorm.rvs(a, b, loc=mu, scale=sigma, size=m)
    elif metric == "NSD":
        # Normalized Standard Deviation around 1, truncated between 0 and 3
        lower, upper = 0, 3
        if not sd:
            sd = 0.5
        mu, sigma = 1, sd  # mean and standard deviation
        a, b = (lower - mu) / sigma, (upper - mu) / sigma
        values = truncnorm.rvs(a, b, loc=mu, scale=sigma, size=m)

    index = [f"member {i+1}" for i in range(m)]
    return Series(values, index=index)
