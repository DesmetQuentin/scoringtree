from typing import Optional
import pandas as pd
import numpy as np
from scipy.stats import truncnorm

__all__ = ["random_statistics"]


def random_statistics(metric: str, sd: Optional[float], m: int = 10) -> pd.Series:
    """
    Generate an ensemble of random values representing a selected metric.

    Parameters:
    metric (str): The metric to generate. Must be one of {'MB', 'CC', 'NSD'}.
    m (int): The number of members in the ensemble.

    Returns:
    pd.Series: A pandas Series indexed with "member 1", "member 2", ..., "member n".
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
    return pd.Series(values, index=index)
