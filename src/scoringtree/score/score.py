import logging
from typing import Optional, Tuple, TypeVar

import numpy as np
from bigtree import find_full_path, postorder_iter
from pandas import Series

from ..tree.weightednode import WeightedNode
from .config import ScoringConfig, _config
from .metric import Metric

__all__ = [
    "compute_leaf_scores",
    "compute_scores",
]

log = logging.getLogger(__name__)

T = TypeVar("T", bound=WeightedNode)


def _apply_delta_sigma(
    data: Series, config: ScoringConfig, scale_ensemble: Optional[Series] = None
) -> Series:
    """Apply tolerance and scale factor to the input data.

    This function transforms the input data by adding a tolerance delta
    (calculated based on the tolerance parameter and maximum data value)
    and then scaling it by a scale factor sigma
    (calculated based on the mean of the shifted data).
    - Delta shifts data rightward, towards 0 (ideal value)
    - Sigma centers the ensemble average around -1

    Args:
        data: The input pandas Series to be transformed.
        config: The scoring configuration.
        scale_ensemble: Optional standardized pandas Series from which delta and
            sigma are computed instead of `data` (the ensemble average of
            `scale_ensemble`, not of `data`, is then centered around -1).

    Returns:
        The transformed pandas Series after applying the transformation.
    """
    if scale_ensemble is None:
        scale_ensemble = data
    delta = config.config["tolerance_parameter"] * abs(max(scale_ensemble))
    sigma = 1 / abs((scale_ensemble + delta).mean())
    return sigma * (data + delta)


def _is_perfect(data: Series) -> bool:
    """Checks whether all standardized values are ideal (0), ignoring NaNs."""
    values = data.dropna()
    return not values.empty and bool((values == 0).all())


def _apply_exponential_scoring(
    data: Series, config: ScoringConfig
) -> Tuple[Series, int]:
    """Applies exponential scoring to the input data and returns the scored data and convergence flag.

    This function iteratively searches for the optimal beta value for which
    the tuning metric satisfies a target. It applies an exponential scoring
    function to the data using the optimal beta.

    Args:
        data: The input pandas Series to be scored.
        config: The scoring configuration.

    Returns:
        A tuple containing:
            - The transformed pandas Series
                after applying exponential scoring.
            - A convergence flag (0 if converged, 1 if not).
    """
    beta_bounds = config.config["exp_beta_bounds"]
    values = data.to_numpy(dtype=float)
    convergence_flag: int = 0

    for iteration, beta_inc in enumerate(config.config["exp_beta_increments"]):
        beta_iter = np.arange(
            beta_bounds[0], beta_bounds[1] + beta_inc, beta_inc, dtype=float
        )
        # One row of scores per candidate beta
        score_mesh = beta_iter[:, np.newaxis] ** values[np.newaxis, :]
        metric_array = [config._tuning_metric(scores) for scores in score_mesh]
        target = config._metric_target(metric_array)
        matches = np.flatnonzero(np.asarray(metric_array) == target)
        if matches.size == 0:
            raise ValueError(
                "'exp_metric_target' must return one of the tuning metric values."
            )
        beta_opt_i = int(matches[0])  # first one in case of a tie
        beta_opt = float(beta_iter[beta_opt_i])

        # An optimum on the edge of the search range is not a converged one. The
        # lower edge only matters for the first pass, which spans the whole range.
        if beta_opt_i == len(beta_iter) - 1 or (iteration == 0 and beta_opt_i == 0):
            convergence_flag = 1
            break

        beta_bounds = (beta_opt - beta_inc, beta_opt + beta_inc)

    return beta_opt**data, convergence_flag


def _apply_cubic_scoring(data: Series, config: ScoringConfig) -> Tuple[Series, int]:
    """Applies cubic scoring to the input data.

    This function uses the pre-configured cubic scoring function
    (config._cubic_scoring) to transform the data.

    Args:
        data: The input pandas Series to be scored.
        config: The scoring configuration.

    Returns:
        A tuple containing:
            - The transformed pandas Series after applying cubic scoring.
            - A convergence flag (always 0 for cubic scoring).
    """
    return data.apply(config._cubic_scoring), 0


def _apply_linear_scoring(data: Series, config: ScoringConfig) -> Tuple[Series, int]:
    """Applies linear scoring to the input data.

    This function uses the pre-configured linear scoring function
    (config._linear_scoring) to transform the data.

    Args:
        data: The input pandas Series to be scored.
        config: The scoring configuration.

    Returns:
        A tuple containing:
            - The transformed pandas Series after applying linear scoring.
            - A convergence flag (always 0 for linear scoring).
    """
    return data.apply(config._linear_scoring), 0


def compute_leaf_scores(
    data_: Series,
    metric: Metric,
    scale_ensemble: Optional[Series] = None,
    raise_error: bool = True,
    config: Optional[ScoringConfig] = None,
) -> Tuple[Series, int]:
    """Computes scores for leaf nodes based on the provided data and metric.

    This function performs the following steps to compute scores:

    1. Checks data validity against the metric's bounds.
    2. Standardizes the data using the metric's transformation function.
    3. Applies a tolerance and a scaling factor to the standardized data.
    4. Applies the appropriate scoring profile (exponential, cubic, or linear) based on the configuration.

    Args:
        data (Series): The pandas Series containing the data for the leaf node.
        metric (Metric): The metric object defining the scoring criteria.
        scale_ensemble (Series, optional): Data of a scaling ensemble, from which
            the tolerance and the scale factor (step 3) are computed instead of
            `data`. Each score then depends only on its own data and on the
            scaling ensemble, not on the rest of `data` (e.g. to score a subset,
            or another period, on a fixed ensemble's scale). The exponential
            profile still tunes its beta on `data`.
        raise_error (bool, optional): What to do with a perfect ensemble (all
            values ideal), which is pointless to rank. If True (default), raise a
            ValueError; if False, give a score of 1 to every value. Imperfect
            data on a perfect scaling ensemble is refused in any case.
        config (ScoringConfig, optional): The configuration to use. Defaults to
            the one modified by 'configure_scoring'.

    Returns:
        Tuple[Series, int]: A tuple containing:
            - The pandas Series of computed scores for the leaf node.
            - An exit flag (0 if successful, 1 if exponential scoring did not converge).

    Raises:
        ValueError: If the data is invalid for the metric, if the ensemble is
            perfect (unless `raise_error` is False), or if the scaling ensemble is
            perfect while the data is not.
    """
    config = _config if config is None else config

    # 1. Data validity check
    if not (data_.apply(metric.valid_data)).all():
        raise ValueError(f"Invalid data ({data_}) for metric '{metric.name}'")
    if (
        scale_ensemble is not None
        and not (scale_ensemble.apply(metric.valid_data)).all()
    ):
        raise ValueError(
            f"Invalid scale_ensemble ({scale_ensemble}) for metric '{metric.name}'"
        )
    data = data_.copy()

    # 2. Standardization: x -> X
    # - Function based on the metric
    # - X < 0
    # - X increases with performance
    # - 0 corresponds to the ideal value
    data = data.apply(metric.transform)
    if scale_ensemble is not None:
        scale_ensemble = scale_ensemble.apply(metric.transform)

    # A perfect ensemble has no scale: its average cannot be centered around -1
    if _is_perfect(data if scale_ensemble is None else scale_ensemble):
        if scale_ensemble is not None and not _is_perfect(data):
            raise ValueError(
                f"Perfect scaling ensemble for metric '{metric.name}': all its "
                "values are ideal, so it provides no scale to score imperfect data."
            )
        if raise_error:
            raise ValueError(
                f"Perfect ensemble for metric '{metric.name}': all values are ideal, "
                "so there is nothing to rank. Use 'raise_error=False' to give them "
                "all a score of 1."
            )
        log.warning(
            f"Perfect ensemble for metric '{metric.name}': all scores set to 1."
        )
        return data.where(data.isna(), 1.0).astype(float), 0

    # 3. Applies tolerance (delta) and scale factor (sigma)
    # - Tolerance shifts data rightward, towards 0 (ideal value)
    # - Scale factor centers the ensemble average around -1
    data = _apply_delta_sigma(data, config, scale_ensemble)

    # 4. Applies the chosen scoring profile
    if config.config["profile"] == "exponential":
        data, exit_flag = _apply_exponential_scoring(data, config)
    elif config.config["profile"] == "cubic":
        data, exit_flag = _apply_cubic_scoring(data, config)
    else:  # 'linear'
        data, exit_flag = _apply_linear_scoring(data, config)

    return data, exit_flag


def _check_leaf_score_exit(flag: int, name: str) -> None:
    """Checks the exit flag from leaf score computation and raises an error if not converged.

    This function is used to raise a RuntimeError if the
    exponential scoring algorithm did not converge during leaf score
    computation.

    Args:
        flag (int): The exit flag from the compute_leaf_scores function (0 for success, 1 for non-convergence).
        name (str): The name of the node for which the scores were being computed.

    Raises:
        RuntimeError: If the flag indicates non-convergence of exponential scoring.
    """
    if flag == 1:
        raise RuntimeError(
            f"Beta iterations did not converge when computing the scores for {name}. "
            "Possible causes: a beta range too narrow (see 'exp_beta_bounds') or a "
            "tolerance delta too large (see 'tolerance_parameter')."
        )


def compute_scores(
    root_: T,
    scale_ensemble: Optional[T] = None,
    raise_error: bool = True,
    config: Optional[ScoringConfig] = None,
) -> T:
    """Computes scores for all nodes in a tree, starting from the leaves.

    This function performs a post-order traversal of the tree. For each leaf
    node, it computes the score using the corresponding metric and its data.
    For non-leaf nodes, it aggregates the scores of its children.

    Args:
        root (T): The root node of the tree.
        scale_ensemble (T, optional): A tree holding the data of a scaling
            ensemble on leaves at the same paths. When given, each leaf is
            scored on the scale of that ensemble's data (see
            `compute_leaf_scores`).
        raise_error (bool, optional): Whether to refuse leaves holding a perfect
            ensemble (default) or to score them 1 (see `compute_leaf_scores`).
        config (ScoringConfig, optional): The configuration to use. Defaults to
            the one modified by 'configure_scoring'.

    Returns:
        T: The root node of the tree with updated scores.

    Raises:
        ValueError: If a leaf node is missing data or data type information,
            if (with `scale_ensemble`) a leaf has no data in it, or if a
            leaf cannot be scored (see `compute_leaf_scores`).
    """
    config = _config if config is None else config

    root = root_.copy()
    root.empty_data()

    for node in postorder_iter(root):
        if node.is_leaf:
            node_ = find_full_path(root_, node.path_name)
            if node_.data is None:
                raise ValueError(
                    f"Missing data for {node_.path_name}. Can't compute leaf scores."
                )
            if node_.data_type is None:
                raise ValueError(
                    f"Missing data type for {node_.path_name}. Can't compute leaf scores."
                )
            scale_data = None
            if scale_ensemble is not None:
                scale_node = find_full_path(scale_ensemble, node.path_name)
                if scale_node is None or scale_node.data is None:
                    raise ValueError(
                        f"Missing scaling ensemble data for {node.path_name}. "
                        "Can't compute leaf scores."
                    )
                scale_data = scale_node.data
            if node_.data_type not in config.metrics:
                raise ValueError(
                    f"Unknown data type for {node_.path_name}: no metric named "
                    f"'{node_.data_type}' (available: {sorted(config.metrics)})."
                )
            metric = config.metrics[node_.data_type]
            try:
                node.data, exit_flag = compute_leaf_scores(
                    node_.data, metric, scale_data, raise_error, config
                )
            except ValueError as e:
                raise ValueError(
                    f"Can't compute leaf scores for {node.path_name}. {e}"
                ) from e
            _check_leaf_score_exit(exit_flag, node.path_name)
            node.data_type = f"Leaf scores (from {node_.data_type})"

        else:
            node.aggregate_children_data()
            node.data_type = "Aggregated scores"

    return root
