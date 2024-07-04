import logging
from typing import TypeVar, Tuple
import numpy as np
from pandas import Series

from bigtree import find_full_path, postorder_iter

from ..tree.weightednode import WeightedNode
from .metric import Metric
from . import _config, configure

__all__ = [
    "compute_leaf_scores",
    "compute_scores",
]

log = logging.getLogger(__name__)

T = TypeVar("T", bound=WeightedNode)


def _apply_delta_sigma(data: Series) -> Series:
    """Apply tolerance and scale factor to the input data.

    This function transforms the input data by adding a tolerance delta
    (calculated based on the tolerance parameter and maximum data value)
    and then scaling it by a scale factor sigma
    (calculated based on the mean of the shifted data).
    - Delta shifts data rightward, towards 0 (ideal value)
    - Sigma centers the ensemble average around -1

    Args:
        data: The input pandas Series to be transformed.

    Returns:
        The transformed pandas Series after applying the transformation.
    """
    delta = _config.config["tolerance_parameter"] * abs(max(data))
    sigma = 1 / abs((data + delta).mean())
    return sigma * (data + delta)


def _apply_exponential_scoring(data: Series) -> Tuple[Series, int]:
    """Applies exponential scoring to the input data and
       returns the scored data and convergence flag.

    This function iteratively searches for the optimal beta value for which
    the tuning metric satisfies a target. It applies an exponential scoring 
    function to the data using the optimal beta.

    Args:
        data: The input pandas Series to be scored.

    Returns:
        A tuple containing:
            - The transformed pandas Series
                after applying exponential scoring.
            - A convergence flag (0 if converged, 1 if not).
    """
    beta_bounds = _config.config["exp_beta_bounds"]
    convergence_flag: int = 0

    def exponential(x: float, beta: float) -> float:
        return beta**x

    for beta_inc in _config.config["exp_beta_increments"]:

        beta_iter = np.arange(
            beta_bounds[0], beta_bounds[1] + beta_inc, beta_inc
        )

        # Computes the score for all (x, beta) in (data, beta_inc)
        score_mesh = np.vectorize(exponential)(
            data, np.array([[b] for b in beta_iter])
        )

        # Computes the tuning metric for all beta in beta_inc
        metric_array = [
            _config._tuning_metric(score_mesh[i])
            for i in range(len(beta_iter))
        ]

        # Computes the target for this metric
        target = _config._metric_target(metric_array)

        # Finds the location of the target
        beta_opt_i = np.where(metric_array == target)[0]

        # Deduces beta_opt from its location in beta_iter
        beta_opt = float(beta_iter[beta_opt_i])

        # Convergence check
        if beta_opt_i >= len(beta_iter) - 1:
            convergence_flag = 1
            break

        # Prepares the next iteration with a finer precision
        beta_bounds = (beta_opt - beta_inc, beta_opt + beta_inc)

    def _exponential(x: float) -> float:
        return exponential(x, beta_opt)

    return data.apply(_exponential), convergence_flag


def _apply_cubic_scoring(data: Series) -> Tuple[Series, int]:
    """Applies cubic scoring to the input data.

    This function uses the pre-configured cubic scoring function
    (_config._cubic_scoring) to transform the data.

    Args:
        data: The input pandas Series to be scored.

    Returns:
        A tuple containing:
            - The transformed pandas Series after applying cubic scoring.
            - A convergence flag (always 0 for cubic scoring).
    """
    return data.apply(_config._cubic_scoring), 0


def _apply_linear_scoring(data: Series) -> Tuple[Series, int]:
    """Applies linear scoring to the input data.

    This function uses the pre-configured linear scoring function
    (_config._linear_scoring) to transform the data.

    Args:
        data: The input pandas Series to be scored.

    Returns:
        A tuple containing:
            - The transformed pandas Series after applying linear scoring.
            - A convergence flag (always 0 for linear scoring).
    """
    return data.apply(_config._linear_scoring), 0


def compute_leaf_scores(data: Series, metric: Metric) -> Tuple[Series, int]:
    """Computes scores for leaf nodes based on the provided data and metric.

    This function performs the following steps to compute scores:

    1. Checks data validity against the metric's bounds.
    2. Standardizes the data using the metric's transformation function.
    3. Applies a tolerance and a scaling factor to the standardized data.
    4. Applies the appropriate scoring profile (exponential, cubic, or linear)
        based on the configuration.

    Args:
        data (Series):
            The pandas Series containing the data for the leaf node.
        metric (Metric): The metric object defining the scoring criteria.

    Returns:
        Tuple[Series, int]: A tuple containing:
            - The pandas Series of computed scores for the leaf node.
            - An exit flag
                (0 if successful, 1 if exponential scoring did not converge).

    Raises:
        ValueError: If the data is invalid for the metric.
    """
    if not _config.is_ready:
        log.info("Auto-run `scoringtree.configure_score()`...")
        configure()

    # 0. Data validity check
    if not (data.apply(metric.valid_data)).all():
        raise ValueError("Invalide data ({data}) for metric `{metric.name}`")
    _data = data.copy()

    # 1. Standardization: x -> X
    """
    - Function based on the metric
    - X < 0
    - X increases with performance
    - 0 corresponds to the ideal value
    """
    _data = _data.apply(metric.transform)

    # 2. Applies tolerance (delta) and scale factor (sigma)
    """
    - Tolerance shifts data rightward, towards 0 (ideal value)
    - Scale factors centers the ensemble average around -1
    """
    _data = _apply_delta_sigma(_data)

    # 3. Applies the chosen scoring profile
    if _config.config["profile"] == "exponential":
        _data, exit_flag = _apply_exponential_scoring(_data)
    elif _config.config["profile"] == "cubic":
        _data, exit_flag = _apply_cubic_scoring(_data)
    else:  # 'linear'
        _data, exit_flag = _apply_linear_scoring(_data)

    return _data, exit_flag


def _check_leaf_score_exit(flag: int, name: str) -> None:
    """Checks the exit flag from leaf score computation
       and raises an error if not converged.

    This function is used to log an error and raise a RuntimeError if the
    exponential scoring algorithm did not converge during leaf score
    computation.

    Args:
        flag (int): The exit flag from the compute_leaf_scores function
            (0 for success, 1 for non-convergence).
        name (str):
            The name of the node for which the scores were being computed.

    Raises:
        RuntimeError:
            If the flag indicates non-convergence of exponential scoring.
    """
    if flag == 1:
        log.error("Beta iterations did not converge")
        log.error(f"when computing the scores for {name}.")
        log.error(
            "Possible causes can be a beta range too narrow " +
            "(see `exp_beta_bounds`),"
        )
        log.error(
            "or a tolerance delta too large (see `tolerance_parameter`)."
        )
        raise RuntimeError(
            "Beta iterations did not converge. See `logging` errors."
        )


def compute_scores(root: T) -> T:
    """Computes scores for all nodes in a tree, starting from the leaves.

    This function performs a post-order traversal of the tree. For each leaf
    node, it computes the score using the corresponding metric and its data.
    For non-leaf nodes, it aggregates the scores of its children.

    Args:
        root (T): The root node of the tree.

    Returns:
        T: The root node of the tree with updated scores.

    Raises:
        ValueError: If a leaf node is missing data or data type information.
    """
    if not _config.is_ready:
        log.info("Auto-run `scoringtree.configure_score()`...")
        configure()

    _root = root.copy()
    _root.empty_data()
    
    for _node in postorder_iter(_root):

        if _node.is_leaf:
            node = find_full_path(root, _node.path_name)
            if node.data is None:
                raise ValueError(
                    f"Missing data for {node.path_name}." +
                    " Can't compute leaf scores."
                )
            if node.data_type is None:
                raise ValueError(
                    f"Missing data type for {node.path_name}." +
                    " Can't compute leaf scores."
                )
            _node.data, exit_flag = compute_leaf_scores(
                node.data, _config.metrics[node.data_type]
            )
            _check_leaf_score_exit(exit_flag, _node.path_name)
            _node.data_type = "Leaf scores"

        else:
            _node.aggregate_children_data()
            _node.data_type = "Aggregated scores"
    
    return _root
