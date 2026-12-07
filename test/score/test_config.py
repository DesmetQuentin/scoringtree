import pickle

import pandas as pd
import pytest

from scoringtree import (
    Metric,
    ScoringConfig,
    ValidationError,
    bash_to_tree,
    compute_leaf_scores,
    compute_scores,
    configure_scoring,
    get_default_config,
)


@pytest.mark.parametrize("profile", ["exponential", "cubic", "linear"])
def test_every_profile_can_be_configured(profile):
    configure_scoring(parameters=dict(profile=profile))
    assert get_default_config().parameters["profile"] == profile


@pytest.mark.parametrize("key", ["exp_tuning_metric", "exp_metric_target"])
def test_tuning_functions_may_be_given_as_strings(key):
    configure_scoring(parameters={key: "lambda values: max(values)"})
    assert get_default_config().parameters[key] == "lambda values: max(values)"


@pytest.mark.parametrize(
    "parameters, error",
    [
        (dict(profile="mistake"), ValueError),
        (dict(profile=["cubic"]), ValueError),
        (dict(profile=None), ValueError),
        (dict(cubic_steepness=-1), ValueError),
        (dict(cubic_steepness=101), ValueError),
        (dict(cubic_steepness=float("nan")), ValueError),
        (dict(cubic_steepness=float("inf")), ValueError),
        (dict(cubic_steepness="50"), TypeError),
        (dict(cubic_steepness=True), TypeError),
        (dict(tolerance_parameter=-0.1), ValueError),
        (dict(tolerance_parameter=1), ValueError),
        (dict(tolerance_parameter=float("nan")), ValueError),
        (dict(tolerance_parameter=None), TypeError),
        (dict(exp_beta_bounds=(1, 2, 3)), ValueError),
        (dict(exp_beta_bounds=(2, 1)), ValueError),
        (dict(exp_beta_bounds=(1, 1)), ValueError),
        (dict(exp_beta_bounds=(2, 0.5)), ValueError),
        (dict(exp_beta_bounds=(0.5, 2)), ValueError),
        (dict(exp_beta_bounds=(1, float("inf"))), ValueError),
        (dict(exp_beta_bounds=(float("nan"), 2)), ValueError),
        (dict(exp_beta_bounds=2), TypeError),
        (dict(exp_beta_bounds=(1, "2")), TypeError),
        (dict(exp_beta_increments=[]), ValueError),
        (dict(exp_beta_increments=[1, 3]), ValueError),
        (dict(exp_beta_increments=[1, 0]), ValueError),
        (dict(exp_beta_increments=[1, 0.1, -0.01]), ValueError),
        (dict(exp_beta_increments=[1, float("nan")]), ValueError),
        (dict(exp_beta_increments=[1, "0.1"]), TypeError),
        (dict(exp_beta_increments=0.1), TypeError),
        (dict(exp_beta_increments=[20, 10, 1], exp_beta_bounds=(1, 10)), ValueError),
        (dict(exp_tuning_metric="labda E: np.std(E)"), ValueError),
        (dict(exp_tuning_metric=100), TypeError),
        (dict(exp_metric_target="labda std: max(std)"), ValueError),
        (dict(exp_metric_target=100), TypeError),
    ],
)
def test_invalid_parameters_are_refused(parameters, error):
    with pytest.raises(error):
        configure_scoring(parameters=parameters)


def test_numpy_numbers_are_valid_parameters():
    import numpy as np

    configure_scoring(
        parameters=dict(
            cubic_steepness=np.float64(20),
            tolerance_parameter=np.float32(0.25),
            exp_beta_bounds=(np.int64(1), np.int64(10)),
            exp_beta_increments=[np.float64(1), 0.1],
        )
    )


@pytest.mark.parametrize(
    "overrides",
    [
        dict(parameters=dict(profile="typo")),
        dict(parameters=dict(profile="linear", exp_beta_bounds=(1, 1.5))),
        dict(parameters=dict(profile="linear"), metrics={"bad": dict(transform=3)}),
    ],
)
def test_failed_update_keeps_the_same_default_object(overrides):
    before = get_default_config()
    with pytest.raises((TypeError, ValueError)):
        configure_scoring(**overrides)
    assert get_default_config() is before


def test_misspelled_key_raises_ValueError():
    with pytest.raises(ValueError, match="cubic_steepnes"):
        configure_scoring(parameters=dict(cubic_steepnes=10))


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
    assert get_default_config().metrics["b"].bounds == (0, None)


class TestScoringConfig:
    def test_is_independent_from_the_default(self):
        linear = ScoringConfig(parameters=dict(profile="linear"))
        assert linear.parameters["profile"] == "linear"
        assert get_default_config().parameters["profile"] == "cubic"

    def test_two_configurations_give_independent_results(self):
        data = pd.Series([-0.2, -1.0, -1.8])
        metric = Metric("m", transform=lambda x: x)
        cubic = ScoringConfig()
        linear = ScoringConfig(parameters=dict(profile="linear"))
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


class TestScoringConfigIsImmutable:
    def test_attributes_cannot_be_reassigned_or_deleted(self):
        config = ScoringConfig()
        with pytest.raises(AttributeError, match="replace"):
            config.parameters = {}
        with pytest.raises(AttributeError, match="replace"):
            config.anything = 1
        with pytest.raises(AttributeError, match="replace"):
            del config.parameters

    def test_parameters_and_metrics_are_read_only(self):
        config = ScoringConfig()
        with pytest.raises(TypeError):
            config.parameters["profile"] = "typo"
        with pytest.raises(TypeError):
            config.metrics["new"] = Metric(name="new")
        assert config.parameters["profile"] == "cubic"

    def test_sequences_are_tuples(self):
        config = ScoringConfig(
            parameters=dict(exp_beta_bounds=[1, 10], exp_beta_increments=[1, 0.1])
        )
        assert config.parameters["exp_beta_bounds"] == (1, 10)
        assert config.parameters["exp_beta_increments"] == (1, 0.1)

    def test_changing_the_argument_afterwards_changes_nothing(self):
        increments = [1, 0.1]
        config = ScoringConfig(parameters=dict(exp_beta_increments=increments))
        increments.append(5)
        assert config.parameters["exp_beta_increments"] == (1, 0.1)


class TestReplace:
    def test_returns_a_modified_copy(self):
        config = ScoringConfig()
        other = config.replace(parameters=dict(profile="linear"))
        assert other.parameters["profile"] == "linear"
        assert config.parameters["profile"] == "cubic"
        assert other is not config

    def test_keeps_what_is_not_overridden(self):
        config = ScoringConfig(parameters=dict(cubic_steepness=10), metrics={"a": {}})
        other = config.replace(parameters=dict(profile="linear"))
        assert other.parameters["cubic_steepness"] == 10
        assert set(other.metrics) == set(config.metrics)

    def test_adds_metrics(self):
        other = ScoringConfig().replace(metrics={"mine": dict(bounds=(0, None))})
        assert other.metrics["mine"].bounds == (0, None)
        assert "mine" not in ScoringConfig().metrics

    def test_reads_a_yaml_file(self, tmp_path):
        file = tmp_path / "config.yaml"
        file.write_text("config:\n  profile: linear\n", encoding="utf-8")
        assert ScoringConfig().replace(str(file)).parameters["profile"] == "linear"

    def test_invalid_override_raises_and_leaves_the_original_untouched(self):
        config = ScoringConfig()
        with pytest.raises(ValueError):
            config.replace(parameters=dict(profile="typo"))
        assert config == ScoringConfig()


class TestEqualityAndRepresentation:
    def test_equal_when_parameters_and_metrics_are_equal(self):
        assert ScoringConfig() == ScoringConfig()
        assert ScoringConfig(parameters=dict(profile="linear")) != ScoringConfig()
        assert ScoringConfig(metrics={"a": {}}) != ScoringConfig()
        assert ScoringConfig() != "ScoringConfig()"

    def test_is_not_hashable(self):
        with pytest.raises(TypeError):
            hash(ScoringConfig())

    def test_representation(self):
        assert "ScoringConfig(parameters=" in repr(ScoringConfig())
        assert "'MB'" in repr(ScoringConfig())


class TestPickling:
    def test_default_configuration_survives_pickling(self):
        config = ScoringConfig()
        assert pickle.loads(pickle.dumps(config)) == config

    def test_configuration_with_string_parameters_and_metrics_survives_pickling(self):
        config = ScoringConfig(
            parameters=dict(
                profile="exponential",
                exp_tuning_metric="lambda s: np.var(s)",
                exp_beta_bounds=(1, 20),
            ),
            metrics={"mine": dict(bounds=(0, None), transform="lambda x: -x")},
        )
        restored = pickle.loads(pickle.dumps(config))
        assert restored == config
        assert restored.metrics["mine"].standardize(2) == -2

    def test_restored_configuration_scores_like_the_original(self):
        config = ScoringConfig(parameters=dict(profile="linear"))
        restored = pickle.loads(pickle.dumps(config))
        data = pd.Series([-0.2, -1.0, -1.8])
        metric = Metric(name="m", transform="lambda x: x")
        pd.testing.assert_series_equal(
            compute_leaf_scores(data, metric, config=config),
            compute_leaf_scores(data, metric, config=restored),
        )

    def test_configuration_with_a_lambda_cannot_be_pickled(self):
        config = ScoringConfig(parameters=dict(exp_metric_target=lambda m: max(m)))
        with pytest.raises((pickle.PicklingError, AttributeError)):
            pickle.dumps(config)

    def test_scores_can_be_computed_in_another_process(self):
        from concurrent.futures import ProcessPoolExecutor

        config = ScoringConfig(parameters=dict(profile="linear"))
        data = pd.Series([-0.2, -1.0, -1.8])
        with ProcessPoolExecutor(max_workers=1) as pool:
            scores = pool.submit(
                compute_leaf_scores, data, Metric(name="MB"), config=config
            ).result()
        pd.testing.assert_series_equal(
            scores, compute_leaf_scores(data, Metric(name="MB"), config=config)
        )


class TestDefaultConfiguration:
    def test_configure_replaces_the_default_without_modifying_the_old_one(self):
        before = get_default_config()
        configure_scoring(parameters=dict(profile="linear"))
        after = get_default_config()
        assert before.parameters["profile"] == "cubic"
        assert after.parameters["profile"] == "linear"
        assert after is not before

    def test_scoring_uses_the_default_at_call_time(self):
        data = pd.Series([-0.2, -1.0, -1.8])
        metric = Metric(name="m", transform="lambda x: x")
        cubic = compute_leaf_scores(data, metric)
        configure_scoring(parameters=dict(profile="linear"))
        assert not compute_leaf_scores(data, metric).equals(cubic)


class TestMalformedYaml:
    def _load(self, tmp_path, text):
        path = tmp_path / "c.yaml"
        path.write_text(text)
        return ScoringConfig(path)

    @pytest.mark.parametrize("text", ["hello", "- a\n- b\n", "3"])
    def test_a_file_which_is_not_a_mapping(self, tmp_path, text):
        with pytest.raises(ValidationError, match="must hold the mappings"):
            self._load(tmp_path, text)

    @pytest.mark.parametrize("text", ["config: [1, 2]", "metrics: foo", "config: 3"])
    def test_a_section_which_is_not_a_mapping(self, tmp_path, text):
        with pytest.raises(ValidationError, match="must be a mapping"):
            self._load(tmp_path, text)

    def test_a_metric_which_is_not_a_mapping(self, tmp_path):
        with pytest.raises(ValidationError, match="metric 'X'"):
            self._load(tmp_path, "metrics:\n  X: foo\n")

    def test_a_metric_with_an_unknown_key(self, tmp_path):
        with pytest.raises(ValidationError, match=r"\['bound'\].*'X'"):
            self._load(tmp_path, "metrics:\n  X:\n    bound: [0, 1]\n")

    def test_a_number_written_without_a_dot_hints_at_the_yaml_spelling(self, tmp_path):
        with pytest.raises(TypeError, match="1.0e-3"):
            self._load(tmp_path, "config:\n  tolerance_parameter: 1e-3\n")
        assert self._load(
            tmp_path, "config:\n  tolerance_parameter: 1.0e-3\n"
        ).parameters["tolerance_parameter"] == pytest.approx(1e-3)

    def test_config_argument_which_is_not_a_mapping(self):
        with pytest.raises(TypeError, match="must be a mapping"):
            ScoringConfig(parameters=[1, 2])


class TestConfigIsFinalAndMessagesAreExact:
    def test_the_class_is_final_so_replace_and_pickling_cannot_lose_a_subclass(self):
        assert getattr(ScoringConfig, "__final__", False)

    def test_beta_bounds_message_says_at_least_1(self):
        with pytest.raises(ValidationError, match="at least 1"):
            ScoringConfig(parameters=dict(exp_beta_bounds=(0.5, 30)))
        config = ScoringConfig(parameters=dict(exp_beta_bounds=(1, 30)))
        assert config.parameters["exp_beta_bounds"] == (1, 30)


class TestBetaGridNeedsAnInteriorPoint:
    def test_an_increment_covering_the_whole_range_is_refused(self):
        with pytest.raises(ValidationError, match="at most half the range"):
            ScoringConfig(
                parameters=dict(exp_beta_bounds=(1, 2), exp_beta_increments=(1,))
            )

    def test_half_the_range_is_enough(self):
        config = ScoringConfig(
            parameters=dict(exp_beta_bounds=(1, 3), exp_beta_increments=(1,))
        )
        assert config.parameters["exp_beta_increments"] == (1,)


class TestUnreadableYaml:
    def test_invalid_yaml_is_a_ValidationError(self, tmp_path):
        path = tmp_path / "c.yaml"
        path.write_text("config: {profile: [")
        with pytest.raises(ValidationError, match="not valid YAML"):
            ScoringConfig(path)

    def test_a_file_which_is_not_utf8_is_a_ValidationError(self, tmp_path):
        path = tmp_path / "c.yaml"
        path.write_bytes(b"config: {profile: \xff\xfe}")
        with pytest.raises(ValidationError, match="UTF-8"):
            ScoringConfig(path)

    def test_a_missing_file_stays_an_OSError(self, tmp_path):
        with pytest.raises(OSError):
            ScoringConfig(tmp_path / "missing.yaml")


class TestParametersArgument:
    """'config' is a ScoringConfig everywhere, and the mapping is 'parameters'."""

    def test_the_old_name_is_refused(self):
        with pytest.raises(TypeError):
            ScoringConfig(config=dict(profile="linear"))
        with pytest.raises(TypeError):
            ScoringConfig().replace(config=dict(profile="linear"))
        with pytest.raises(TypeError):
            configure_scoring(config=dict(profile="linear"))
