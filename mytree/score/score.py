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
    delta = _config.config["tolerance_parameter"] * abs(max(data))
    sigma = 1 / abs((data + delta).mean())
    return sigma * (data + delta)


def _apply_exponential_scoring(data: Series) -> Tuple[Series, int]:
    beta_bounds = _config.config["exp_beta_bounds"]
    tuning_metric = _config.config["exp_tuning_metric"]
    metric_target = _config.config["exp_metric_target"]
    convergence_flag: int = 0

    def exponential(x: float, beta: float) -> float:
        return beta**x

    for beta_inc in _config.config["exp_beta_increments"]:

        beta_iter = np.arange(beta_bounds[0], beta_bounds[1], beta_inc)

        # Compute the score for all (x, beta) in (data, beta_inc)
        score_mesh = np.vectorize(exponential)(*np.meshgrid(data, beta_inc))

        # Compute the tuning metric for all beta in beta_inc
        metric_array = [tuning_metric(score_mesh[:][i]) for i in range(len(beta_iter))]

        # Compute the target for this metric
        target = metric_target(metric_array)

        # Find the location of the target
        beta_opt_i = np.where(metric_array == target)[0]

        # Deduce beta_opt from its location in beta_iter
        beta_opt = float(beta_iter[beta_opt_i])

        # Convergence check
        if beta_opt_i >= len(beta_iter) - 1:
            convergence_flag = 1
            break

        # Prepare the next iteration with a finer precision
        beta_bounds = (beta_opt - beta_inc, beta_opt + 2 * beta_inc)

    def _exponential(x: float) -> float:
        return exponential(x, beta_opt)

    return data.apply(_exponential), convergence_flag


def _apply_cubic_scoring(data: Series) -> Tuple[Series, int]:
    return data.apply(_config._cubic_scoring), 0


def _apply_linear_scoring(data: Series) -> Tuple[Series, int]:
    return data.apply(_config._linear_scoring), 0


def compute_leaf_scores(data: Series, metric: Metric) -> Tuple[Series, int]:
    if not _config.ready:
        log.info("Auto-run `mytree.score.configure()`...")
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

    # 2. Apply tolerance (delta) and scale factor (sigma)
    """
    - Tolerance shifts data rightward, towards 0 (ideal value)
    - Scale factors centers the ensemble average around -1
    """
    _data = _apply_delta_sigma(_data)

    # 3. Apply the chosen scoring profile
    if _config.config["profile"] == "exponential":
        _data, exit_flag = _apply_exponential_scoring(_data)
    elif _config.config["profile"] == "cubic":
        _data, exit_flag = _apply_cubic_scoring(_data)
    else:  # 'linear'
        _data, exit_flag = _apply_linear_scoring(_data)

    return _data, exit_flag


def _check_leaf_score_exit(flag: int, name: str) -> None:
    if flag == 1:
        log.error("Beta iterations did not converge")
        log.error(f"when computing the scores for {name}.")
        log.error(
            "Possible causes can be a beta range too narrow (see `exp_beta_bounds`),"
        )
        log.error("or a tolerance delta too large (see `tolerance_parameter`).")
        raise RuntimeError("Beta iterations did not converge. See log errors.")


def compute_scores(root: T) -> T:
    if not _config.ready:
        log.info("Auto-run `mytree.score.configure()`...")
        configure()
    _root = root.copy()
    _root.empty_data()
    for _node in postorder_iter(_root):
        if _node.is_leaf:
            node = find_full_path(root, _node.path_name)
            if node.data is None:
                raise ValueError(
                    f"Missing data for {node.path_name}. Can't compute leaf scores."
                )
            if node.data_type is None:
                raise ValueError(
                    f"Missing data type for {node.path_name}. Can't compute leaf scores."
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
