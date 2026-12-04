import pandas as pd
import pytest

from scoringtree import Metric, bash_to_tree, configure_scoring
from scoringtree.score import _config, score


class TestComputeLeafScores:
    def test_invalid_data_raises_ValueError(self):
        metric = Metric(bounds=(1, 2))
        data = pd.Series([1, 2, 3])
        with pytest.raises(ValueError):
            score.compute_leaf_scores(data, metric)

    def test_autoconf(self, rng):
        metric = Metric()
        data = pd.Series(rng.random(10))
        _config.reset()
        assert not _config.is_ready
        score.compute_leaf_scores(data, metric)
        assert _config.is_ready

    def test_linear(self, rng):
        metric = Metric()
        data = pd.Series(rng.random(10))
        configure_scoring(config=dict(profile="linear"), reset=True)
        scores, flag = score.compute_leaf_scores(data, metric)
        assert scores.between(0, 1).all()
        assert flag == 0

    def test_cubic(self, rng):
        metric = Metric()
        data = pd.Series(rng.random(10))
        configure_scoring(config=dict(profile="cubic"), reset=True)
        scores, flag = score.compute_leaf_scores(data, metric)
        assert scores.between(0, 1).all()
        assert flag == 0

    def test_exponential_convergence(self):
        metric = Metric(bounds=(None, 0), transform=lambda x: x)
        # data = pd.Series(np.random.uniform(-2, 0, size=30))
        data = pd.Series(
            [
                -0.7210169794983681,
                -0.6297879392044334,
                -0.4962005497854991,
                -1.1239694138925236,
                -1.6480639635112584,
                -0.7435203848476657,
                -0.1935532541163698,
                -1.5499437351849903,
                -1.5832798660564584,
                -0.5905736585334083,
                -1.251734562791501,
                -0.2943003302908498,
                -1.4126461670406298,
                -0.8652101340754959,
                -1.2862405764406304,
                -0.8611108666193164,
                -1.4530555587975136,
                -1.0255028220029745,
                -1.2995061141544788,
                -1.6503203208820971,
                -1.6364984103959974,
                -1.3560905624359954,
                -1.0345097327827237,
                -0.04903110689879764,
                -0.8853387472622247,
                -0.9890168021135932,
                -0.5486048441070135,
                -0.8560542409919416,
                -1.2183612826738726,
                -1.4942710913026347,
            ]
        )
        configure_scoring(config=dict(profile="exponential"), reset=True)
        scores, flag = score.compute_leaf_scores(data, metric)
        assert scores.between(0, 1).all()
        assert flag == 0

    def test_exponential_divergence(self):
        metric = Metric(bounds=(None, 0), transform=lambda x: x)
        data = pd.Series([-2, 0])
        configure_scoring(config=dict(profile="exponential"), reset=True)
        scores, flag = score.compute_leaf_scores(data, metric)
        assert scores.between(0, 1).all()
        assert flag == 1

    def test_scale_ensemble_equal_to_data_changes_nothing(self, rng):
        metric = Metric()
        data = pd.Series(rng.random(10))
        configure_scoring(config=dict(profile="cubic"), reset=True)
        scores, _ = score.compute_leaf_scores(data, metric)
        scores_scaled, _ = score.compute_leaf_scores(data, metric, scale_ensemble=data)
        pd.testing.assert_series_equal(scores, scores_scaled)

    def test_subset_on_given_scale_matches_ensemble(self, rng):
        metric = Metric()
        data = pd.Series(rng.random(10))
        configure_scoring(config=dict(profile="cubic"), reset=True)
        scores, _ = score.compute_leaf_scores(data, metric)
        subset = data.iloc[[2, 5]]
        scores_sub, _ = score.compute_leaf_scores(subset, metric, scale_ensemble=data)
        pd.testing.assert_series_equal(scores.iloc[[2, 5]], scores_sub)

    def test_exponential_tied_optima_flags_non_convergence(self):
        configure_scoring(config=dict(profile="exponential"), reset=True)
        _, flag = score.compute_leaf_scores(pd.Series([-1.0, -1.0]), Metric())
        assert flag == 1

    def test_perfect_ensemble_is_refused_by_default(self):
        with pytest.raises(ValueError, match="Perfect ensemble"):
            score.compute_leaf_scores(pd.Series([0.0, 0.0]), Metric())

    @pytest.mark.parametrize("profile", ["cubic", "linear", "exponential"])
    def test_perfect_ensemble_scores_1_without_raise_error(self, profile):
        configure_scoring(config=dict(profile=profile), reset=True)
        scores, flag = score.compute_leaf_scores(
            pd.Series([0.0, 0.0]), Metric(), raise_error=False
        )
        assert (scores == 1).all()
        assert flag == 0

    @pytest.mark.parametrize("raise_error", [True, False])
    def test_imperfect_data_on_perfect_scale_ensemble_is_always_refused(
        self, raise_error
    ):
        with pytest.raises(ValueError, match="Perfect scaling ensemble"):
            score.compute_leaf_scores(
                pd.Series([0.0, 1.0]),
                Metric(),
                scale_ensemble=pd.Series([0.0, 0.0]),
                raise_error=raise_error,
            )

    def test_perfect_data_on_imperfect_scale_ensemble_scores_1(self):
        scores, _ = score.compute_leaf_scores(
            pd.Series([0.0, 0.0]), Metric(), scale_ensemble=pd.Series([0.0, 1.0])
        )
        assert scores.to_list() == pytest.approx([1, 1])

    def test_metric_target_outside_tuning_values_raises_ValueError(self):
        configure_scoring(
            config=dict(profile="exponential", exp_metric_target=lambda m: -1),
            reset=True,
        )
        with pytest.raises(ValueError):
            score.compute_leaf_scores(pd.Series([-1.0, -2.0]), Metric())

    def test_invalid_scale_ensemble_raises_ValueError(self):
        metric = Metric(bounds=(1, 2))
        data = pd.Series([1, 2])
        with pytest.raises(ValueError):
            score.compute_leaf_scores(data, metric, scale_ensemble=pd.Series([1, 3]))


class TestComputeScores:
    def test_autoconf(self, rng):
        _config.reset()
        assert not _config.is_ready
        data = pd.Series(rng.uniform(-1, 1, size=10))
        root = bash_to_tree("a/{b,c}")
        root.children[0].data = data
        root.children[0].data_type = "CC"
        root.children[1].data = data
        root.children[1].data_type = "CC"
        score.compute_scores(root)
        assert _config.is_ready

    def test_null_data_raises_ValueError(self):
        root = bash_to_tree("a/{b,c}")
        assert root.children[0].data is None
        assert root.children[1].data is None
        with pytest.raises(ValueError):
            score.compute_scores(root)

    def test_null_datatype_raises_ValueError(self, rng):
        root = bash_to_tree("a/{b,c}")
        data = pd.Series(rng.uniform(-1, 1, size=10))
        root.children[0].data = data
        root.children[1].data = data
        assert root.children[0].data_type is None
        assert root.children[1].data_type is None
        with pytest.raises(ValueError):
            score.compute_scores(root)

    def test_exponential_divergence_raises_RuntimeError(self):
        metric = Metric(name="test", bounds=(None, 0), transform=lambda x: x)
        data = pd.Series([-2, 0])
        configure_scoring(
            config=dict(profile="exponential"), metrics={"test": metric}, reset=True
        )
        root = bash_to_tree("a/{b,c}")
        root.children[0].data = data
        root.children[0].data_type = "test"
        root.children[1].data = data
        root.children[1].data_type = "test"
        with pytest.raises(RuntimeError):
            score.compute_scores(root)

    def test_subset_on_given_scale_matches_ensemble(self, rng):
        configure_scoring(config=dict(profile="cubic"), reset=True)
        ensemble = bash_to_tree("a/{b,c}")
        for child in ensemble.children:
            child.data = pd.Series(rng.uniform(-1, 1, size=10))
            child.data_type = "CC"
        subset = bash_to_tree("a/{b,c}")
        for child, ens_child in zip(subset.children, ensemble.children, strict=True):
            child.data = ens_child.data.iloc[[2, 5]]
            child.data_type = "CC"
        scores = score.compute_scores(ensemble)
        scores_sub = score.compute_scores(subset, scale_ensemble=ensemble)
        pd.testing.assert_series_equal(scores.data.iloc[[2, 5]], scores_sub.data)

    def test_missing_scale_ensemble_data_raises_ValueError(self, rng):
        configure_scoring(config=dict(profile="cubic"), reset=True)
        root = bash_to_tree("a/{b,c}")
        for child in root.children:
            child.data = pd.Series(rng.uniform(-1, 1, size=10))
            child.data_type = "CC"
        scale_ensemble = bash_to_tree("a/{b,c}")
        scale_ensemble.children[0].data = root.children[0].data
        with pytest.raises(ValueError):
            score.compute_scores(root, scale_ensemble=scale_ensemble)

    def test_perfect_leaf_is_refused_with_its_path(self):
        root = bash_to_tree("a/{b,c}")
        for child in root.children:
            child.data = pd.Series([1.0, 1.0])
            child.data_type = "CC"
        with pytest.raises(ValueError, match="/a/b.*Perfect ensemble"):
            score.compute_scores(root)
        assert (score.compute_scores(root, raise_error=False).data == 1).all()
