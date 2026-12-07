"""Property-based tests: Hypothesis generates the inputs, including edge cases."""

import numpy as np
import pandas as pd
from hypothesis import HealthCheck, assume, given, settings
from hypothesis import strategies as st

from scoringtree import Metric, ScoringConfig, WeightedNode, compute_leaf_scores

TOL = 1e-9

settings.register_profile(
    "scoringtree",
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)
PROPERTY = settings(settings.get_profile("scoringtree"))

values = st.lists(st.floats(-1e3, 1e3, allow_subnormal=False), min_size=1, max_size=20)
configs = st.fixed_dictionaries(
    {
        "profile": st.sampled_from(["cubic", "linear"]),
        "cubic_steepness": st.floats(0, 100),
        "tolerance_parameter": st.floats(0, 0.99),
    }
)
weights = st.lists(st.floats(1e-3, 1e3), min_size=1, max_size=10)


def score_values(data, config):
    # Excludes values so close to ideal that the scale factor overflows
    largest = max(abs(v) for v in data)
    assume(largest == 0 or largest > 1e-6)
    scores = compute_leaf_scores(
        pd.Series(data),
        Metric("MB"),
        on_perfect="one",
        config=ScoringConfig(parameters=config),
    )
    return scores.to_numpy()


@PROPERTY
@given(data=values, config=configs)
def test_scores_lie_between_0_and_1(data, config):
    scores = score_values(data, config)
    assert ((scores >= -TOL) & (scores <= 1 + TOL)).all()


@PROPERTY
@given(data=values, config=configs)
def test_better_data_never_scores_lower(data, config):
    scores = score_values(data, config)
    best_first = np.argsort(np.abs(data), kind="stable")
    assert (np.diff(scores[best_first]) <= TOL).all()


@PROPERTY
@given(data=values, config=configs, random=st.randoms(use_true_random=False))
def test_scores_do_not_depend_on_ordering(data, config, random):
    order = list(range(len(data)))
    random.shuffle(order)
    scores = score_values(data, config)
    shuffled = score_values([data[i] for i in order], config)
    np.testing.assert_allclose(shuffled, scores[order], atol=1e-7)


@PROPERTY
@given(sibling_weights=weights)
def test_sibling_relative_weights_sum_to_1(sibling_weights):
    root = WeightedNode("root")
    for i, weight in enumerate(sibling_weights):
        WeightedNode(f"n{i}", weight=weight, parent=root)
    assert abs(sum(child.rweight for child in root.children) - 1) < TOL
