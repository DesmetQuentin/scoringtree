"""A score must never exceed 1, whatever the data, the reference and the configuration.

The risky situations are the ones where the data is scored against a separate
scale ensemble: data better than the reference, far worse than the reference,
identical to it, or a single value. They are combined with every profile, with
tolerances up to the maximum, and with the extreme cubic steepnesses.
"""

import numpy as np
import pandas as pd
import pytest
from hypothesis import HealthCheck, assume, given, settings
from hypothesis import strategies as st

from scoringtree import (
    ConvergenceError,
    Metric,
    ScoringConfig,
    bash_to_tree,
    compute_leaf_scores,
    compute_scores,
)

# Floating-point slack: 1 may be exceeded by rounding only
TOL = 1e-9

MB = Metric(name="MB", bounds=(None, None), transform=lambda x: -abs(x))

PROFILES = ["linear", "cubic", "exponential"]
STEEPNESSES = [0, 50, 100]  # 0 gives the cubic whose curve turns back down after 0
TOLERANCES = [0, 0.3, 0.5, 0.9, 0.99]

# (id, data, scale ensemble): the situations in which Z could end above 0
SITUATIONS = {
    "data better than the ensemble": ([0, 1, 2], [2, 3, 4]),
    "data much better than the ensemble": ([0.001, 0.002, 0.003], [10, 20, 30]),
    "data far worse than the ensemble": ([100, 200, 300], [0.1, 0.2, 0.3]),
    "data worse than the ensemble": ([4, 5, 6], [1, 2, 3]),
    "data identical to the ensemble": ([1, 2, 3], [1, 2, 3]),
    "data perfect, ensemble imperfect": ([0, 0, 0], [1, 2, 3]),
    "one value above the ensemble best": ([0.5, 3, 4], [1, 2, 3]),
    "single data value": ([0.5], [1, 2, 3]),
    "single reference value": ([0, 1, 2], [1]),
    "mixed signs": ([-3, 0, 2], [-1, 4, -2]),
    "huge magnitudes": ([1e6, 2e6, 3e6], [1e-3, 2e-3, 3e-3]),
}


def score(data, ensemble, profile, steepness=50, tolerance=0.5):
    """Scores `data` on `ensemble`, returning the scores of a diverged search too.

    Returns None when the exponential beta cannot be tuned on this data (it has no
    spread, or all its scores underflow): there is then nothing to bound.
    """
    config = ScoringConfig(
        config=dict(
            profile=profile,
            cubic_steepness=steepness,
            tolerance_parameter=tolerance,
        )
    )
    try:
        return compute_leaf_scores(
            pd.Series(data, dtype=float),
            MB,
            scale_ensemble=pd.Series(ensemble, dtype=float),
            raise_error=False,
            config=config,
        )
    except ConvergenceError as error:
        return error.scores
    except ValueError as error:
        if "same value for every beta" in str(error):
            return None
        raise


def scored(data, ensemble, profile, steepness=50, tolerance=0.5):
    """Like `score`, skipping the test when the beta cannot be tuned."""
    scores = score(data, ensemble, profile, steepness, tolerance)
    if scores is None:
        pytest.skip("the exponential beta cannot be tuned on this data")
    return scores


def assert_in_unit_interval(scores):
    assert scores.notna().all()
    assert (scores <= 1 + TOL).all(), scores.tolist()
    assert (scores >= -TOL).all(), scores.tolist()


class TestScoresNeverExceed1:
    @pytest.mark.parametrize("situation", SITUATIONS)
    @pytest.mark.parametrize("profile", PROFILES)
    @pytest.mark.parametrize("tolerance", TOLERANCES)
    def test_scale_ensemble_situations(self, situation, profile, tolerance):
        data, ensemble = SITUATIONS[situation]
        assert_in_unit_interval(scored(data, ensemble, profile, tolerance=tolerance))

    @pytest.mark.parametrize("steepness", STEEPNESSES)
    @pytest.mark.parametrize("situation", SITUATIONS)
    @pytest.mark.parametrize("tolerance", TOLERANCES)
    def test_cubic_steepness_extremes(self, steepness, situation, tolerance):
        data, ensemble = SITUATIONS[situation]
        scores = score(data, ensemble, "cubic", steepness, tolerance)
        assert_in_unit_interval(scores)

    def test_data_better_than_the_ensemble_with_tolerance(self):
        # Used to give [1.25, 1.0, 0.75] with the linear profile
        scores = score([0, 1, 2], [2, 3, 4], "linear", tolerance=0.5)
        np.testing.assert_allclose(scores, [1.0, 0.75, 0.5])

    def test_best_data_value_scores_1_at_most_with_the_cubic_that_turns_down(self):
        # With a steepness of 0 the cubic profile decreases after 0: the perfect
        # value used to score 0.78 against 1.0 for a worse one
        scores = score([0, 1, 2], [2, 3, 4], "cubic", steepness=0, tolerance=0.5)
        assert scores.iloc[0] == pytest.approx(1.0)
        assert scores.is_monotonic_decreasing

    def test_perfect_data_on_an_imperfect_ensemble_scores_1(self):
        for tolerance in TOLERANCES:
            scores = score([0, 0], [1, 3], "linear", tolerance=tolerance)
            np.testing.assert_allclose(scores, [1.0, 1.0])

    def test_reference_scored_on_itself_averages_one_half_with_linear(self):
        # sigma centers the reference on Z = -1, which the linear profile maps to 0.5
        ensemble = [1, 2, 3, 4]
        scores = score(ensemble, ensemble, "linear", tolerance=0.5)
        assert_in_unit_interval(scores)
        assert scores.mean() == pytest.approx(0.5)

    @pytest.mark.parametrize("tolerance", TOLERANCES)
    def test_data_as_its_own_reference_changes_nothing(self, tolerance):
        data = pd.Series([0.5, 1.5, 4.0, 2.0])
        config = ScoringConfig(
            config=dict(profile="linear", tolerance_parameter=tolerance)
        )
        alone = compute_leaf_scores(data, MB, config=config)
        scaled = compute_leaf_scores(data, MB, scale_ensemble=data, config=config)
        pd.testing.assert_series_equal(alone, scaled)


class TestRankingIsPreserved:
    @pytest.mark.parametrize("situation", SITUATIONS)
    @pytest.mark.parametrize("profile", PROFILES)
    @pytest.mark.parametrize("steepness", STEEPNESSES)
    def test_better_data_never_scores_lower(self, situation, profile, steepness):
        data, ensemble = SITUATIONS[situation]
        scores = scored(data, ensemble, profile, steepness, tolerance=0.5)
        best_first = np.argsort(np.abs(data), kind="stable")
        assert (np.diff(scores.to_numpy()[best_first]) <= TOL).all()


class TestTreeScoresNeverExceed1:
    @pytest.mark.parametrize("situation", SITUATIONS)
    @pytest.mark.parametrize("profile", ["linear", "cubic"])
    def test_every_node_stays_within_0_and_1(self, situation, profile):
        data, ensemble = SITUATIONS[situation]
        root = bash_to_tree("a/{b,c}")
        reference = bash_to_tree("a/{b,c}")
        for child, ref_child in zip(root.children, reference.children, strict=True):
            child.data = pd.Series(data, dtype=float)
            child.data_type = "MB"
            ref_child.data = pd.Series(ensemble, dtype=float)
            ref_child.data_type = "MB"
        config = ScoringConfig(
            config=dict(profile=profile, cubic_steepness=0, tolerance_parameter=0.5)
        )
        scored = compute_scores(
            root, scale_ensemble=reference, raise_error=False, config=config
        )
        for node in [scored, *scored.descendants]:
            assert_in_unit_interval(node.data)


class TestPositiveTransformIsRefused:
    positive = Metric(name="positive", bounds=(None, None), transform=lambda x: x)

    def test_positive_data_raises_ValueError(self):
        with pytest.raises(ValueError, match="positive"):
            compute_leaf_scores(pd.Series([1.0, 2.0, 3.0]), self.positive)

    def test_a_single_positive_value_is_enough(self):
        with pytest.raises(ValueError, match="positive"):
            compute_leaf_scores(pd.Series([-2.0, -1.0, 0.5]), self.positive)

    def test_positive_scale_ensemble_raises_ValueError(self):
        with pytest.raises(ValueError, match="positive"):
            compute_leaf_scores(
                pd.Series([-1.0, -2.0]),
                self.positive,
                scale_ensemble=pd.Series([1.0, 2.0]),
            )

    def test_non_positive_transform_is_accepted(self):
        scores = compute_leaf_scores(pd.Series([-1.0, -2.0, 0.0]), self.positive)
        assert_in_unit_interval(scores)


# Property-based: random data, random reference, any configuration
values = st.lists(st.floats(-1e3, 1e3, allow_subnormal=False), min_size=1, max_size=15)
configs = st.fixed_dictionaries(
    {
        "cubic_steepness": st.floats(0, 100),
        "tolerance_parameter": st.floats(0, 0.99),
    }
)
PROPERTY = settings(
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)


def usable(data, ensemble):
    """Excludes a perfect reference (refused) and ones so near ideal sigma overflows."""
    assume(max(abs(v) for v in ensemble) > 1e-6)


@PROPERTY
@given(
    data=values,
    ensemble=values,
    config=configs,
    profile=st.sampled_from(["linear", "cubic"]),
)
def test_random_scale_ensembles_never_give_more_than_1(data, ensemble, config, profile):
    usable(data, ensemble)
    scores = score(
        data,
        ensemble,
        profile,
        steepness=config["cubic_steepness"],
        tolerance=config["tolerance_parameter"],
    )
    assert_in_unit_interval(scores)


@PROPERTY
@given(
    data=values,
    ensemble=values,
    config=configs,
    profile=st.sampled_from(["linear", "cubic"]),
)
def test_random_scale_ensembles_preserve_the_ranking(data, ensemble, config, profile):
    usable(data, ensemble)
    scores = score(
        data,
        ensemble,
        profile,
        steepness=config["cubic_steepness"],
        tolerance=config["tolerance_parameter"],
    ).to_numpy()
    best_first = np.argsort(np.abs(data), kind="stable")
    assert (np.diff(scores[best_first]) <= TOL).all()


@settings(PROPERTY, max_examples=25)
@given(data=values, ensemble=values, tolerance=st.floats(0, 0.99))
def test_random_scale_ensembles_never_give_more_than_1_exponential(
    data, ensemble, tolerance
):
    usable(data, ensemble)
    scores = score(data, ensemble, "exponential", tolerance=tolerance)
    assume(scores is not None)
    assert_in_unit_interval(scores)
