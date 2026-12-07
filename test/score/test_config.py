import pandas as pd
import pytest

from scoringtree import (
    Metric,
    ScoringConfig,
    bash_to_tree,
    compute_leaf_scores,
    compute_scores,
    configure_scoring,
)
from scoringtree.score import _config


class TestScoreConfig:
    def test_exponential(self):
        config = dict(profile="exponential")
        configure_scoring(config=config, reset=True)

    def test_cubic(self):
        config = dict(profile="cubic")
        configure_scoring(config=config, reset=True)

    def test_linear(self):
        config = dict(profile="linear")
        configure_scoring(config=config, reset=True)

    def test_eval_exptuningmetric(self):
        config = dict(profile="exponential", exp_tuning_metric="lambda E: np.std(E)")
        configure_scoring(config=config, reset=True)

    def test_eval_expmetrictarget(self):
        config = dict(profile="exponential", exp_metric_target="lambda std: max(std)")
        configure_scoring(config=config, reset=True)

    def test_config_errors(self):
        config_error = [
            (
                dict(
                    profile="mistake",
                ),
                ValueError,
            ),
            (
                dict(
                    cubic_steepness=-1,
                ),
                ValueError,
            ),
            (
                dict(
                    cubic_steepness=101,
                ),
                ValueError,
            ),
            (
                dict(
                    tolerance_parameter=-0.1,
                ),
                ValueError,
            ),
            (
                dict(
                    tolerance_parameter=1,
                ),
                ValueError,
            ),
            (
                dict(
                    exp_beta_bounds=(1, 2, 3),
                ),
                ValueError,
            ),
            (
                dict(
                    exp_beta_bounds=(2, 1),
                ),
                ValueError,
            ),
            (
                dict(
                    exp_beta_bounds=(1, 1),
                ),
                ValueError,
            ),
            (
                dict(
                    exp_beta_bounds=(2, 0.5),
                ),
                ValueError,
            ),
            (
                dict(
                    exp_beta_bounds=(0.5, 2),
                ),
                ValueError,
            ),
            (
                dict(
                    exp_beta_increments=[],
                ),
                ValueError,
            ),
            (
                dict(
                    exp_beta_increments=[1, 3],
                ),
                ValueError,
            ),
            (
                dict(
                    exp_beta_increments=[1, 0.1, -0.01],
                ),
                ValueError,
            ),
            (
                dict(
                    exp_tuning_metric="labda E: np.std(E)",
                ),
                ValueError,
            ),
            (
                dict(
                    exp_tuning_metric=100,
                ),
                TypeError,
            ),
            (
                dict(
                    exp_metric_target="labda std: max(std)",
                ),
                ValueError,
            ),
            (
                dict(
                    exp_metric_target=100,
                ),
                TypeError,
            ),
            (
                dict(
                    exp_beta_increments=[20, 10, 1],
                    exp_beta_bounds=(1, 10),
                ),
                ValueError,
            ),
        ]
        for config, error in config_error:
            with pytest.raises(error):
                configure_scoring(config=config, reset=True)


@pytest.mark.parametrize(
    "config, error",
    [
        (dict(tolerance_parameter=float("nan")), ValueError),
        (dict(cubic_steepness=float("nan")), ValueError),
        (dict(cubic_steepness=float("inf")), ValueError),
        (dict(cubic_steepness="50"), TypeError),
        (dict(cubic_steepness=True), TypeError),
        (dict(tolerance_parameter=None), TypeError),
        (dict(exp_beta_bounds=(1, float("inf"))), ValueError),
        (dict(exp_beta_bounds=(float("nan"), 2)), ValueError),
        (dict(exp_beta_bounds=2), TypeError),
        (dict(exp_beta_bounds=(1, "2")), TypeError),
        (dict(exp_beta_increments=0.1), TypeError),
        (dict(exp_beta_increments=[1, float("nan")]), ValueError),
        (dict(exp_beta_increments=[1, "0.1"]), TypeError),
        (dict(profile=["cubic"]), ValueError),
        (dict(profile=None), ValueError),
    ],
)
def test_non_finite_and_mistyped_parameters_are_refused(config, error):
    with pytest.raises(error):
        configure_scoring(config=config)


def test_numpy_numbers_are_valid_parameters():
    import numpy as np

    configure_scoring(
        config=dict(
            cubic_steepness=np.float64(20),
            tolerance_parameter=np.float32(0.25),
            exp_beta_bounds=(np.int64(1), np.int64(10)),
            exp_beta_increments=[np.float64(1), 0.1],
        )
    )


def snapshot():
    return dict(_config.config), dict(_config.metrics)


@pytest.mark.parametrize(
    "overrides",
    [
        dict(config=dict(profile="linear", exp_beta_bounds=(1, 1.5))),
        dict(config=dict(profile="linear"), metrics={"bad": dict(transform=3)}),
    ],
)
def test_failed_update_leaves_configuration_untouched(overrides):
    before = snapshot()
    with pytest.raises((TypeError, ValueError)):
        configure_scoring(**overrides)
    assert snapshot() == before


def test_misspelled_key_raises_ValueError():
    with pytest.raises(ValueError, match="cubic_steepnes"):
        configure_scoring(config=dict(cubic_steepnes=10))


def test_zero_increment_raises_ValueError():
    with pytest.raises(ValueError, match="exp_beta_increments"):
        configure_scoring(config=dict(exp_beta_increments=[1, 0]))


@pytest.mark.parametrize("content", ["", "config:\nmetrics:\n", "metrics:\n  new:\n"])
def test_empty_yaml_sections_are_accepted(tmp_path, content):
    file = tmp_path / "config.yaml"
    file.write_text(content, encoding="utf-8")
    configure_scoring(str(file))


def test_unknown_yaml_section_raises_ValueError(tmp_path):
    file = tmp_path / "config.yaml"
    file.write_text("metric:\n  new: {}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="metric"):
        configure_scoring(str(file))


def test_metrics_can_mix_objects_and_dictionaries():
    configure_scoring(
        metrics={"a": Metric(name="a"), "b": dict(bounds=(0, None))},
    )
    assert _config.metrics["b"].bounds == (0, None)


class TestScoringConfig:
    def test_is_independent_from_the_default(self):
        linear = ScoringConfig(config=dict(profile="linear"))
        assert linear.config["profile"] == "linear"
        assert _config.config["profile"] == "cubic"

    def test_two_configurations_give_independent_results(self):
        data = pd.Series([-0.2, -1.0, -1.8])
        metric = Metric("m", transform=lambda x: x)
        cubic = ScoringConfig()
        linear = ScoringConfig(config=dict(profile="linear"))
        first = compute_leaf_scores(data, metric, config=cubic)
        other = compute_leaf_scores(data, metric, config=linear)
        again = compute_leaf_scores(data, metric, config=cubic)
        assert not first.equals(other)
        pd.testing.assert_series_equal(first, again)

    def test_compute_scores_uses_its_metrics(self):
        config = ScoringConfig(metrics={"mine": dict(transform="lambda x: -abs(x)")})
        root = bash_to_tree("a/{b,c}")
        for child in root.children:
            child.data = pd.Series([1.0, 2.0])
            child.data_type = "mine"
        assert compute_scores(root, config=config).data is not None
        with pytest.raises(ValueError, match="/a/b.*mine"):
            compute_scores(root)


@pytest.mark.parametrize(
    "metrics",
    [
        {"a": Metric(name="b")},
        {"a": dict(name="b", bounds=(0, None))},
    ],
)
def test_metric_named_differently_from_its_key_raises_ValueError(metrics):
    with pytest.raises(ValueError, match="'a'.*'b'"):
        configure_scoring(metrics=metrics)
