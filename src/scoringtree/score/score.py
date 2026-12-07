import logging
from typing import Any, Callable, Literal, Optional, Sequence, Tuple, TypeVar, Union

import numpy as np
import pandas as pd
from bigtree import postorder_iter
from pandas import Series

from ..errors import ConvergenceError, ValidationError
from ..tree.weightednode import WeightedNode, _to_series
from ._expression import compile_expression
from .config import ScoringConfig, get_default_config
from .metric import Metric

__all__ = [
    "compute_leaf_scores",
    "compute_scores",
]

log = logging.getLogger(__name__)

T = TypeVar("T", bound=WeightedNode)


def _function(value: Union[str, Callable[..., Any]]) -> Callable[..., Any]:
    """Returns a parameter given as an expression string or as a function."""
    return compile_expression(value) if isinstance(value, str) else value


def _apply_delta_sigma(
    data: Series, config: ScoringConfig, scale_ensemble: Optional[Series] = None
) -> Tuple[Series, Series]:
    """Apply tolerance and scale factor to the input data.

    This function transforms the input data by adding a tolerance delta
    (calculated based on the tolerance parameter and maximum data value)
    and then scaling it by a scale factor sigma
    (calculated based on the mean of the shifted data).
    - Delta shifts data rightward, towards 0 (ideal value), but never beyond it
    - Sigma centers the ensemble average around -1

    The delta always comes from `data`, so the shifted data stays at or below 0
    whatever the scale ensemble is, and a score cannot exceed 1. The scale
    ensemble only provides sigma, computed from its own shifted values.

    Args:
        data: The input pandas Series to be transformed.
        config: The scoring configuration.
        scale_ensemble: Optional standardized pandas Series from which sigma is
            computed instead of `data` (the ensemble average of `scale_ensemble`,
            not of `data`, is then centered around -1).

    Returns:
        The transformed data, and the transformed scale ensemble (the transformed
        data itself when there is no scale ensemble), which shares its sigma.
    """
    tolerance = config.parameters["tolerance_parameter"]
    delta = tolerance * abs(max(data))
    if scale_ensemble is None:
        scale_ensemble, scale_delta = data, delta
    else:
        scale_delta = tolerance * abs(max(scale_ensemble))
    with np.errstate(all="ignore"):
        sigma = 1 / abs((scale_ensemble + scale_delta).mean())
        scaled_data = sigma * (data + delta)
        scaled_reference = (
            scaled_data
            if scale_ensemble is data
            else sigma * (scale_ensemble + scale_delta)
        )
    if (
        not np.isfinite(sigma)
        or sigma <= 0
        or not np.isfinite(scaled_data.to_numpy(dtype=float)).all()
        or not np.isfinite(scaled_reference.to_numpy(dtype=float)).all()
    ):
        raise ValidationError(
            "The scale factor cannot be computed: the standardized values are too "
            "large or too small (their average overflows or underflows). Rescale "
            "the data, e.g. express it in other units."
        )
    return scaled_data, scaled_reference


def _check_usable(data: Series, label: str, metric: Metric) -> None:
    """Refuses empty data and data holding NaN or infinite values.

    Raises:
        ValidationError: If the data is empty or not finite.
    """
    if data.empty:
        raise ValidationError(
            f"Empty {label} for metric '{metric.name}': nothing to score."
        )
    if (
        not pd.api.types.is_numeric_dtype(data)
        or pd.api.types.is_bool_dtype(data)
        or pd.api.types.is_complex_dtype(data)
    ):
        raise ValidationError(
            f"The {label} for metric '{metric.name}' must hold real numbers, "
            f"not '{data.dtype}' (booleans and complex numbers are refused too). "
            "Convert it first, e.g. with 'astype(float)'."
        )
    if not np.isfinite(data.to_numpy(dtype=float)).all():
        raise ValidationError(
            f"Non-finite {label} ({data.tolist()}) for metric '{metric.name}': "
            "NaN and infinite values must be removed or replaced first."
        )


def _standardize(data: Series, metric: Metric) -> Series:
    """Applies the transform of the metric, naming the metric if it fails.

    Raises:
        ValidationError: If the transform raises an exception.
    """
    try:
        return data.apply(metric.standardize).astype(float)
    except Exception as error:
        raise ValidationError(
            f"The transform of metric '{metric.name}' failed on the data "
            f"({type(error).__name__}: {error})."
        ) from error


def _is_perfect(data: Series) -> bool:
    """Checks whether all standardized values are ideal (0)."""
    return bool((data == 0).all())


def _beta_grid(low: float, high: float, increment: float) -> np.ndarray:
    """Lists the betas from 'low' to 'high' by 'increment', never beyond 'high'.

    (np.arange can add a point past its end because of rounding errors.)
    """
    count = int(np.floor((high - low) / increment + 1e-9)) + 1
    return low + increment * np.arange(count, dtype=float)


def _apply_exponential_scoring(
    data: Series, config: ScoringConfig, reference: Optional[Series] = None
) -> Series:
    """Applies exponential scoring to the input data.

    This function iteratively searches for the optimal beta value for which
    the tuning metric satisfies a target. It applies an exponential scoring
    function to the data using the optimal beta.

    Beta is tuned on `reference` when given (the normalized scale ensemble), so
    that it depends on the reference only: a value gets the same score whatever
    the other values scored with it. Without a reference, it is tuned on `data`.

    Args:
        data: The input pandas Series to be scored.
        config: The scoring configuration.
        reference: Optional normalized Series on which beta is tuned, instead of
            `data`. Typically a reference ensemble when `data` is too small for
            the tuning to converge.

    Returns:
        The transformed pandas Series after applying exponential scoring.

    Raises:
        ValidationError: If the tuning metric does not vary with beta (e.g. data
            or reference without spread), so that no beta can be chosen.
        ConvergenceError: If the optimal beta lies on the edge of the search range.
    """
    if not data.any():
        # Perfect data: every beta gives a score of 1
        return Series(1.0, index=data.index)

    tuning_metric = _function(config.parameters["exp_tuning_metric"])
    metric_target = _function(config.parameters["exp_metric_target"])
    beta_bounds = config.parameters["exp_beta_bounds"]
    values = (data if reference is None else reference).to_numpy(dtype=float)
    converged = True

    for iteration, beta_inc in enumerate(config.parameters["exp_beta_increments"]):
        beta_iter = _beta_grid(beta_bounds[0], beta_bounds[1], beta_inc)
        # One row of scores per candidate beta
        score_mesh = beta_iter[:, np.newaxis] ** values[np.newaxis, :]
        metric_array = [tuning_metric(scores) for scores in score_mesh]
        if iteration == 0 and np.allclose(
            metric_array, metric_array[0], rtol=1e-9, atol=1e-12
        ):
            # Every beta is as good as any other: the optimum would be picked
            # among rounding errors
            raise ValidationError(
                "The tuning metric ('exp_tuning_metric') takes the same value for "
                "every beta, so no beta can be chosen. This happens when the data "
                "(or the reference ensemble) has no spread, e.g. a single value or identical values."
            )
        target = metric_target(metric_array)
        matches = np.flatnonzero(np.asarray(metric_array) == target)
        if matches.size == 0:
            raise ValidationError(
                "'exp_metric_target' must return one of the tuning metric values."
            )
        beta_opt_i = int(matches[0])  # first one in case of a tie
        beta_opt = float(beta_iter[beta_opt_i])

        # An optimum on the edge of the search range is not a converged one. The
        # lower edge only matters for the first pass, which spans the whole range.
        if beta_opt_i == len(beta_iter) - 1 or (iteration == 0 and beta_opt_i == 0):
            converged = False
            break

        beta_bounds = (beta_opt - beta_inc, beta_opt + beta_inc)

    scores = beta_opt**data
    if not converged:
        raise ConvergenceError(
            "Beta iterations did not converge. Possible causes: a beta range too "
            "narrow (see 'exp_beta_bounds') or a tolerance delta too large (see "
            "'tolerance_parameter').",
            scores,
        )
    return scores


def _apply_cubic_scoring(data: Series, config: ScoringConfig) -> Series:
    """Applies cubic scoring to the input data.

    The profile is a cubic polynomial centered on -1, where it equals 0.5. It is
    0 at -2 and below, and 1 at 0. Its steepness around the center is set by the
    'cubic_steepness' parameter.

    Args:
        data: The input pandas Series to be scored.
        config: The scoring configuration.

    Returns:
        The transformed pandas Series after applying cubic scoring.
    """
    # Actual steepness ranges between -50 and 100
    steepness = 1.5 * config.parameters["cubic_steepness"] - 50
    c = (1 - steepness / 100) * 0.5
    a = 0.5 - c
    shifted = data.to_numpy(dtype=float) + 1  # x - (-1)
    scores = np.zeros(len(shifted))
    inside = shifted > -1
    scores[inside] = a * shifted[inside] ** 3 + c * shifted[inside] + 0.5
    return Series(scores, index=data.index)


def _apply_linear_scoring(data: Series, config: ScoringConfig) -> Series:
    """Applies linear scoring to the input data.

    The profile is a straight line equal to 0 at -2 and below, 0.5 at -1 and 1 at 0.

    Args:
        data: The input pandas Series to be scored.
        config: The scoring configuration.

    Returns:
        The transformed pandas Series after applying linear scoring.
    """
    shifted = data.to_numpy(dtype=float) + 1  # x - (-1)
    scores = np.where(shifted > -1, 0.5 * shifted + 0.5, 0.0)
    return Series(scores, index=data.index)


def compute_leaf_scores(
    data: Union[Series, np.ndarray, Sequence[float]],
    metric: Metric,
    *,
    scale_ensemble: Optional[Union[Series, np.ndarray, Sequence[float]]] = None,
    on_perfect: Literal["raise", "one"] = "raise",
    config: Optional[ScoringConfig] = None,
) -> Series:
    """Computes scores for leaf nodes based on the provided data and metric.

    This function performs the following steps to compute scores:

    1. Checks data validity against the metric's bounds.
    2. Standardizes the data using the metric's transformation function.
    3. Applies a tolerance and a scaling factor to the standardized data.
    4. Applies the appropriate scoring profile (exponential, cubic, or linear) based on the configuration.

    Args:
        data (Series, ndarray, list or tuple): The values of the leaf: any ordered
            one-dimensional collection of real numbers. A Series keeps its index,
            which the scores share; the others get a default one.
        metric (Metric): The metric object defining the scoring criteria.
        scale_ensemble (Series, ndarray, list or tuple, optional): Data of a scaling
            ensemble (same kinds as `data`), from which
            the scale factor (step 3) is computed instead of `data` (the
            tolerance still comes from `data`, so that no score exceeds 1). The
            exponential profile also tunes its beta on the scaling ensemble.
            Each score then depends only on its own value and on the scaling
            ensemble, not on the rest of `data`: a value gets the same score
            whatever it is scored with (e.g. to rank a small ensemble, too small
            for the exponential tuning to converge, on the scale of a larger one,
            or to score a subset, or another period). The one exception is a
            nonzero 'tolerance_parameter': the tolerance is taken from the best
            value of `data` (so that no score exceeds 1), hence it depends on
            the batch. It is 0 by default.
        on_perfect ("raise" or "one", optional): What to do with a perfect
            ensemble (all values ideal), which is pointless to rank. With "raise"
            (default), raise a ValidationError; with "one", give a score of 1 to every
            value. Imperfect data on a perfect scaling ensemble is refused in any
            case.
        config (ScoringConfig, optional): The configuration to use. Defaults to
            the one modified by 'configure_scoring'.

    Returns:
        Series: The computed scores for the leaf node.

    Raises:
        TypeError: If the data (or the scaling ensemble) is not an ordered
            one-dimensional collection (e.g. a set or a scalar), or `metric` is not a
            Metric.
        ValidationError: If the data (or the scaling ensemble) is missing, empty,
            multi-dimensional, not made of real numbers (booleans, complex
            numbers and text are refused), holds NaN or infinite values, or is
            invalid for the metric; if the transform of the metric fails or
            returns positive or non-finite values; if the values are so large or
            so small that the scale factor overflows or underflows; if the
            ensemble is perfect (unless `on_perfect` is "one"); if `on_perfect`
            is neither "raise" nor "one"; or if the scaling ensemble is perfect
            while the data is not.
        ConvergenceError: If the beta search of the exponential profile does not
            converge ('on_perfect' does not affect this).
    """
    if not isinstance(metric, Metric):
        raise TypeError(
            f"'metric' must be a Metric, not {type(metric).__name__} ({metric!r})."
        )
    # Same inputs as the data of a node: any ordered one-dimensional collection
    series = _to_series(data, "data")
    if series is None:
        raise ValidationError("There is no data to score.")
    ensemble = (
        None if scale_ensemble is None else _to_series(scale_ensemble, "scale_ensemble")
    )
    scores = _compute_leaf_scores(
        series, metric, scale_ensemble=ensemble, on_perfect=on_perfect, config=config
    )
    # The scores are not the input: whatever its name, they are unnamed
    return scores.rename(None)


def _compute_leaf_scores(
    data: Series,
    metric: Metric,
    *,
    scale_ensemble: Optional[Series],
    on_perfect: str,
    config: Optional[ScoringConfig],
) -> Series:
    """Computes the scores of 'compute_leaf_scores' from Series."""
    config = get_default_config() if config is None else config
    if on_perfect not in ("raise", "one"):
        raise ValidationError(
            f'\'on_perfect\' must be "raise" or "one", not {on_perfect!r}.'
        )

    # 1. Data validity check
    _check_usable(data, "data", metric)
    if scale_ensemble is not None:
        _check_usable(scale_ensemble, "scale_ensemble", metric)
    if not (data.apply(metric.valid_data)).all():
        raise ValidationError(f"Invalid data ({data}) for metric '{metric.name}'")
    if (
        scale_ensemble is not None
        and not (scale_ensemble.apply(metric.valid_data)).all()
    ):
        raise ValidationError(
            f"Invalid scale_ensemble ({scale_ensemble}) for metric '{metric.name}'"
        )
    raw_inputs = {"data": data, "scale_ensemble": scale_ensemble}

    # 2. Standardization: x -> X
    # - Function based on the metric
    # - X < 0
    # - X increases with performance
    # - 0 corresponds to the ideal value
    data = _standardize(data, metric)
    if scale_ensemble is not None:
        scale_ensemble = _standardize(scale_ensemble, metric)
    for label, standardized in (("data", data), ("scale_ensemble", scale_ensemble)):
        if standardized is None:
            continue
        raw = raw_inputs[label]
        assert raw is not None
        if not np.isfinite(standardized.to_numpy(dtype=float)).all():
            raise ValidationError(
                f"The transform of metric '{metric.name}' returned non-finite values "
                f"for the {label} {raw.tolist()}."
            )
        if (standardized > 0).any():
            raise ValidationError(
                f"The transform of metric '{metric.name}' returned positive values "
                f"for the {label} {raw.tolist()}, but standardized values must be 0 "
                "(ideal) or negative."
            )

    # A perfect ensemble has no scale: its average cannot be centered around -1
    if _is_perfect(data if scale_ensemble is None else scale_ensemble):
        if scale_ensemble is not None and not _is_perfect(data):
            raise ValidationError(
                f"Perfect scaling ensemble for metric '{metric.name}': all its "
                "values are ideal, so it provides no scale to score imperfect data."
            )
        if on_perfect == "raise":
            raise ValidationError(
                f"Perfect ensemble for metric '{metric.name}': all values are ideal, "
                "so there is nothing to rank. Use 'on_perfect=\"one\"' to give them "
                "all a score of 1."
            )
        log.warning(
            f"Perfect ensemble for metric '{metric.name}': all scores set to 1."
        )
        return Series(1.0, index=data.index)

    # 3. Applies tolerance (delta) and scale factor (sigma)
    # - Tolerance shifts data rightward, towards 0 (ideal value)
    # - Scale factor centers the ensemble average around -1
    data, reference = _apply_delta_sigma(data, config, scale_ensemble)

    # 4. Applies the chosen scoring profile
    profile = config.parameters["profile"]
    if profile == "exponential":
        return _apply_exponential_scoring(
            data, config, reference if scale_ensemble is not None else None
        )
    elif profile == "cubic":
        return _apply_cubic_scoring(data, config)
    elif profile == "linear":
        return _apply_linear_scoring(data, config)
    raise ValidationError(f"Unknown scoring profile '{profile}'.")  # pragma: no cover


def _find_in_ensemble(
    ensemble: WeightedNode, source: WeightedNode, leaf: WeightedNode
) -> Optional[WeightedNode]:
    """Finds the leaf of the scored tree in the scaling ensemble.

    The ensemble is read as a counterpart of the scored tree, by the first rule
    which applies:

    1. It sits at the scored tree's own position, or above it (its path names are the
       start of the scored tree's): the leaf is followed down from it by names
       (e.g. the ensemble of a whole tree serves one of its subtrees).
    2. It is a root with the same name as the scored tree: it is a standalone
       counterpart of it.
    3. The scored tree is a root: the ensemble is its counterpart, whatever the
       names of the two roots.

    Otherwise, there is no counterpart. Leaves are matched by exact names, only below
    the ensemble, and the node found must be a leaf.
    """
    leaf_names = [node.name for node in leaf.node_path]
    source_names = [node.name for node in source.node_path]
    ensemble_names = [node.name for node in ensemble.node_path]
    if source_names[: len(ensemble_names)] == ensemble_names:
        remaining = leaf_names[len(ensemble_names) :]
    elif ensemble.is_root and ensemble.name == source.name:
        remaining = leaf_names[len(source_names) :]
    elif source.is_root:
        remaining = leaf_names[1:]
    else:
        return None
    found = ensemble
    for name in remaining:
        children = {child.name: child for child in found.children}
        if name not in children:
            return None
        found = children[name]
    return found if found.is_leaf else None


def _check_same_length(tree: WeightedNode, label: str) -> None:
    """Refuses leaves whose data do not all have the same length."""
    lengths = {
        leaf.path_name: len(leaf.data) for leaf in tree.leaves if leaf.data is not None
    }
    if len(set(lengths.values())) > 1:
        raise ValidationError(
            f"All leaves must hold {label} of the same length, got {lengths}."
        )


def compute_scores(
    tree: T,
    *,
    scale_ensemble: Optional[T] = None,
    on_perfect: Literal["raise", "one"] = "raise",
    config: Optional[ScoringConfig] = None,
) -> T:
    """Computes scores for all nodes in a tree, starting from the leaves.

    This function performs a post-order traversal of the tree. For each leaf
    node, it computes the score using the corresponding metric and its data.
    For non-leaf nodes, it aggregates the scores of its children.

    Args:
        tree (T): The root node of the tree.
        scale_ensemble (T, optional): A tree holding the data of a scaling
            ensemble on leaves at the same paths. It is matched to the scored tree
            by position: the ensemble of a whole tree (or of an ancestor) serves
            one of its subtrees; a root with the name of the scored tree serves it
            as a standalone counterpart; the root of a whole tree may have any
            name. Leaves are matched by exact names. When given, each leaf is
            scored on the scale of that ensemble's data (see
            `compute_leaf_scores`). Note that with a nonzero
            'tolerance_parameter', the score of a leaf still depends on the best
            value among the data of that leaf (see `ScoringConfig`).
        on_perfect ("raise" or "one", optional): Whether to refuse leaves holding
            a perfect ensemble ("raise", the default) or to score them 1 ("one",
            see `compute_leaf_scores`).
        config (ScoringConfig, optional): The configuration to use. Defaults to
            the one modified by 'configure_scoring'.

    Returns:
        T: A copy of the tree with updated scores. When `tree` is not a root
            node, the copy is the detached subtree: it has no parent.

    Raises:
        TypeError: If `tree` or `scale_ensemble` is not a WeightedNode.
        ValidationError: If a leaf node is missing data or data type information,
            if the scaling ensemble has no leaf at the path of a scored one,
            if the data of the leaves (or of the scaling ensemble) do not all have
            the same length, if siblings mix weighted and unweighted nodes,
            if (with `scale_ensemble`) a leaf has no data in it, or if a
            leaf cannot be scored (see `compute_leaf_scores`).
        ConvergenceError: If the exponential scoring of a leaf does not converge.
    """
    for label, argument in (
        ("tree", tree),
        ("scale_ensemble", scale_ensemble),
    ):
        if argument is not None and not isinstance(argument, WeightedNode):
            raise TypeError(
                f"'{label}' must be a WeightedNode tree, not {type(argument).__name__}."
            )
    config = get_default_config() if config is None else config

    source = tree
    root = source.copy()
    root.clear_data()

    _check_same_length(source, "data")
    if scale_ensemble is not None:
        _check_same_length(scale_ensemble, "scaling ensemble data")

    # The copy has the structure of the source: its nodes are paired by position, not
    # by path (a name may contain the separator)
    for node, node_ in zip(postorder_iter(root), postorder_iter(source), strict=True):
        if node.is_leaf:
            if node_.data is None:
                raise ValidationError(
                    f"Missing data for {node_.path_name}. Can't compute leaf scores."
                )
            if node_.data_type is None:
                raise ValidationError(
                    f"Missing data type for {node_.path_name}. Can't compute leaf scores."
                )
            scale_data = None
            if scale_ensemble is not None:
                scale_node = _find_in_ensemble(scale_ensemble, source, node_)
                if scale_node is None or scale_node.data is None:
                    raise ValidationError(
                        f"Missing scaling ensemble data for {node.path_name}. "
                        "Can't compute leaf scores."
                    )
                scale_data = scale_node.data
            if node_.data_type not in config.metrics:
                raise ValidationError(
                    f"Unknown data type for {node_.path_name}: no metric named "
                    f"'{node_.data_type}' (available: {sorted(config.metrics)})."
                )
            metric = config.metrics[node_.data_type]
            try:
                node.data = compute_leaf_scores(
                    node_.data,
                    metric,
                    scale_ensemble=scale_data,
                    on_perfect=on_perfect,
                    config=config,
                )
            except ValueError as e:
                raise ValidationError(
                    f"Can't compute leaf scores for {node.path_name}. {e}"
                ) from e
            except ConvergenceError as e:
                raise ConvergenceError(
                    f"Can't compute leaf scores for {node.path_name}. {e}", e.scores
                ) from e
            node.data_type = f"Leaf scores (from {node_.data_type})"

        else:
            node.aggregate_children_data()
            # The relative weights add up to 1 only up to rounding, which could push
            # a weighted mean of scores a few ulps out of [0, 1]
            assert node.data is not None
            node.data = node.data.clip(0.0, 1.0)
            node.data_type = "Aggregated scores"

    # The copy of a subtree is still attached to a copy of the whole tree
    root.parent = None
    return root
