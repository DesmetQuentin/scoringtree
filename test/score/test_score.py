import pickle

import numpy as np
import pandas as pd
import pytest

from scoringtree import (
    ConvergenceError,
    Metric,
    ScoringConfig,
    ScoringTreeError,
    ValidationError,
    WeightedNode,
    bash_to_tree,
    configure_scoring,
)
from scoringtree.score import score


class TestComputeLeafScores:
    def test_invalid_data_raises_ValueError(self):
        metric = Metric("m", bounds=(1, 2))
        data = pd.Series([1, 2, 3])
        with pytest.raises(ValueError):
            score.compute_leaf_scores(data, metric)

    def test_arguments_are_named_as_documented(self):
        data = pd.Series([-0.2, -1.0, -1.8])
        by_keyword = score.compute_leaf_scores(data=data, metric=Metric("MB"))
        pd.testing.assert_series_equal(
            by_keyword, score.compute_leaf_scores(data, Metric("MB"))
        )

    def test_input_data_is_not_modified(self):
        data = pd.Series([-0.2, -1.0, -1.8])
        before = data.copy()
        score.compute_leaf_scores(data, Metric("MB"))
        pd.testing.assert_series_equal(data, before)

    @pytest.mark.parametrize("profile", ["linear", "cubic", "exponential"])
    @pytest.mark.parametrize(
        "values", [[1, 2, 3, np.nan], [np.nan, 1, 2, 3], [1, 2, np.inf], [-np.inf, 1]]
    )
    def test_non_finite_data_raises_ValueError(self, profile, values):
        config = ScoringConfig(parameters=dict(profile=profile))
        with pytest.raises(ValueError, match="Non-finite data"):
            score.compute_leaf_scores(
                pd.Series(values), Metric(name="MB"), config=config
            )

    def test_non_finite_data_raises_ValueError_with_bounds_too(self):
        metric = Metric(name="NSD", bounds=(0, None), transform=lambda x: -abs(x - 1))
        with pytest.raises(ValueError, match="Non-finite data"):
            score.compute_leaf_scores(pd.Series([0.5, np.nan]), metric)

    def test_non_finite_scale_ensemble_raises_ValueError(self):
        with pytest.raises(ValueError, match="Non-finite scale_ensemble"):
            score.compute_leaf_scores(
                pd.Series([1.0, 2.0]),
                Metric(name="MB"),
                scale_ensemble=pd.Series([1.0, np.nan]),
            )

    def test_empty_data_raises_ValueError(self):
        with pytest.raises(ValueError, match="Empty data"):
            score.compute_leaf_scores(pd.Series([], dtype=float), Metric(name="MB"))

    def test_empty_scale_ensemble_raises_ValueError(self):
        with pytest.raises(ValueError, match="Empty scale_ensemble"):
            score.compute_leaf_scores(
                pd.Series([1.0]),
                Metric(name="MB"),
                scale_ensemble=pd.Series([], dtype=float),
            )

    def test_transform_returning_infinity_raises_ValueError(self):
        metric = Metric(name="inf", transform=lambda x: -np.inf if x == 0 else -abs(x))
        with pytest.raises(ValueError, match="non-finite"):
            score.compute_leaf_scores(pd.Series([0.0, 0.5]), metric)

    @pytest.mark.parametrize(
        "values", [[0.3] * 7, [5.0, 5.0, 5.0, 5.0], [2.0, 2.0], [2.0]]
    )
    def test_exponential_without_spread_raises_ValueError(self, values):
        config = ScoringConfig(parameters=dict(profile="exponential"))
        with pytest.raises(ValueError, match="same value for every beta"):
            score.compute_leaf_scores(
                pd.Series(values), Metric(name="MB"), config=config
            )

    def test_exponential_perfect_data_scores_1_on_an_imperfect_scale_ensemble(self):
        config = ScoringConfig(parameters=dict(profile="exponential"))
        scores = score.compute_leaf_scores(
            pd.Series([0.0, 0.0]),
            Metric(name="MB"),
            scale_ensemble=pd.Series([1.0, 3.0]),
            config=config,
        )
        pd.testing.assert_series_equal(scores, pd.Series([1.0, 1.0]))

    def test_exponential_without_spread_is_tunable_with_another_metric(self):
        # The refusal comes from the tuning metric, not from the data alone
        config = ScoringConfig(
            parameters=dict(
                profile="exponential",
                exp_tuning_metric="lambda s: abs(np.mean(s) - 0.5)",
                exp_metric_target="lambda m: min(m)",
            )
        )
        scores = score.compute_leaf_scores(
            pd.Series([2.0, 2.0, 2.0]), Metric(name="MB"), config=config
        )
        np.testing.assert_allclose(scores, 0.5, atol=1e-2)

    def test_default_configuration_needs_no_setup(self, rng):
        data = pd.Series(rng.random(10))
        scores = score.compute_leaf_scores(data, Metric("MB"))
        assert scores.between(0, 1).all()

    def test_linear(self, rng):
        metric = Metric("MB")
        data = pd.Series(rng.random(10))
        configure_scoring(parameters=dict(profile="linear"), reset=True)
        scores = score.compute_leaf_scores(data, metric)
        assert scores.between(0, 1).all()

    def test_cubic(self, rng):
        metric = Metric("MB")
        data = pd.Series(rng.random(10))
        configure_scoring(parameters=dict(profile="cubic"), reset=True)
        scores = score.compute_leaf_scores(data, metric)
        assert scores.between(0, 1).all()

    def test_exponential_convergence(self):
        metric = Metric("m", bounds=(None, 0), transform=lambda x: x)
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
        configure_scoring(parameters=dict(profile="exponential"), reset=True)
        scores = score.compute_leaf_scores(data, metric)
        assert scores.between(0, 1).all()

    def test_exponential_divergence_raises_ConvergenceError(self):
        metric = Metric("m", bounds=(None, 0), transform=lambda x: x)
        data = pd.Series([-2, 0], index=["p", "q"], name="values")
        configure_scoring(parameters=dict(profile="exponential"), reset=True)
        with pytest.raises(ConvergenceError) as error:
            score.compute_leaf_scores(data, metric)
        assert error.value.scores.between(0, 1).all()
        assert error.value.scores.index.equals(data.index)

    def test_ConvergenceError_survives_pickling(self):
        error = pickle.loads(
            pickle.dumps(ConvergenceError("message", pd.Series([1.0])))
        )
        assert str(error) == "message"
        assert error.scores.to_list() == [1.0]

    def test_scale_ensemble_equal_to_data_changes_nothing(self, rng):
        metric = Metric("MB")
        data = pd.Series(rng.random(10))
        configure_scoring(parameters=dict(profile="cubic"), reset=True)
        scores = score.compute_leaf_scores(data, metric)
        scores_scaled = score.compute_leaf_scores(data, metric, scale_ensemble=data)
        pd.testing.assert_series_equal(scores, scores_scaled)

    def test_subset_on_given_scale_matches_ensemble(self, rng):
        metric = Metric("MB")
        data = pd.Series(rng.random(10))
        configure_scoring(parameters=dict(profile="cubic"), reset=True)
        scores = score.compute_leaf_scores(data, metric)
        subset = data.iloc[[2, 5]]
        scores_sub = score.compute_leaf_scores(subset, metric, scale_ensemble=data)
        pd.testing.assert_series_equal(scores.iloc[[2, 5]], scores_sub)

    @pytest.mark.parametrize("value", [True, False, "ONE", None, "raise "])
    def test_invalid_on_perfect_raises_ValueError(self, value):
        with pytest.raises(ValueError, match="on_perfect"):
            score.compute_leaf_scores(
                pd.Series([-1.0, -2.0]), Metric("MB"), on_perfect=value
            )

    def test_perfect_ensemble_is_refused_by_default(self):
        with pytest.raises(ValueError, match="Perfect ensemble"):
            score.compute_leaf_scores(pd.Series([0.0, 0.0]), Metric("MB"))

    @pytest.mark.parametrize("profile", ["cubic", "linear", "exponential"])
    def test_perfect_ensemble_scores_1_with_on_perfect_one(self, profile):
        configure_scoring(parameters=dict(profile=profile), reset=True)
        scores = score.compute_leaf_scores(
            pd.Series([0.0, 0.0]), Metric("MB"), on_perfect="one"
        )
        assert (scores == 1).all()

    @pytest.mark.parametrize("on_perfect", ["raise", "one"])
    def test_imperfect_data_on_perfect_scale_ensemble_is_always_refused(
        self, on_perfect
    ):
        with pytest.raises(ValueError, match="Perfect scaling ensemble"):
            score.compute_leaf_scores(
                pd.Series([0.0, 1.0]),
                Metric("MB"),
                scale_ensemble=pd.Series([0.0, 0.0]),
                on_perfect=on_perfect,
            )

    def test_perfect_data_on_imperfect_scale_ensemble_scores_1(self):
        scores = score.compute_leaf_scores(
            pd.Series([0.0, 0.0]), Metric("MB"), scale_ensemble=pd.Series([0.0, 1.0])
        )
        assert scores.to_list() == pytest.approx([1, 1])

    def test_metric_target_outside_tuning_values_raises_ValueError(self):
        configure_scoring(
            parameters=dict(profile="exponential", exp_metric_target=lambda m: -1),
            reset=True,
        )
        with pytest.raises(ValueError):
            score.compute_leaf_scores(pd.Series([-1.0, -2.0]), Metric("MB"))

    def test_invalid_scale_ensemble_raises_ValueError(self):
        metric = Metric("m", bounds=(1, 2))
        data = pd.Series([1, 2])
        with pytest.raises(ValueError):
            score.compute_leaf_scores(data, metric, scale_ensemble=pd.Series([1, 3]))


class TestComputeScores:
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

    def test_exponential_divergence_raises_ConvergenceError_with_path(self):
        metric = Metric(name="test", bounds=(None, 0), transform=lambda x: x)
        data = pd.Series([-2, 0])
        configure_scoring(
            parameters=dict(profile="exponential"), metrics={"test": metric}, reset=True
        )
        root = bash_to_tree("a/{b,c}")
        root.children[0].data = data
        root.children[0].data_type = "test"
        root.children[1].data = data
        root.children[1].data_type = "test"
        with pytest.raises(ConvergenceError, match="/a/b"):
            score.compute_scores(root)

    def test_subset_on_given_scale_matches_ensemble(self, rng):
        configure_scoring(parameters=dict(profile="cubic"), reset=True)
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

    def test_tree_argument_is_named_as_documented(self, rng):
        root = bash_to_tree("a/{b,c}")
        for leaf in root.leaves:
            leaf.data = pd.Series(rng.uniform(-1, 1, size=5))
            leaf.data_type = "MB"
        by_keyword = score.compute_scores(tree=root)
        pd.testing.assert_series_equal(by_keyword.data, score.compute_scores(root).data)

    def test_scores_of_a_subtree_are_detached_from_the_tree(self, rng):
        root = bash_to_tree("a/{b/{d,e},c/{d,e}}")
        for leaf in root.leaves:
            leaf.data = pd.Series(rng.uniform(-1, 1, size=5))
            leaf.data_type = "MB"
        scored = score.compute_scores(root.children[0])
        assert scored.name == "b"
        assert scored.parent is None
        assert scored.root is scored
        assert [leaf.name for leaf in scored.leaves] == ["d", "e"]
        assert scored.data.between(0, 1).all()
        # The tree which was given is left untouched
        assert root.children[0].parent is root
        assert root.data is None

    def test_missing_scale_ensemble_data_raises_ValueError(self, rng):
        configure_scoring(parameters=dict(profile="cubic"), reset=True)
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
        assert (score.compute_scores(root, on_perfect="one").data == 1).all()


class TestErrorHierarchy:
    def test_errors_derive_from_the_common_base_and_from_the_built_ins(self):
        assert issubclass(ValidationError, ScoringTreeError)
        assert issubclass(ValidationError, ValueError)
        assert issubclass(ConvergenceError, ScoringTreeError)
        assert issubclass(ConvergenceError, RuntimeError)

    def test_invalid_data_is_caught_as_any_of_them(self):
        for error in (ValidationError, ScoringTreeError, ValueError):
            with pytest.raises(error):
                score.compute_leaf_scores(pd.Series([], dtype=float), Metric("MB"))

    def test_invalid_configuration_raises_ValidationError(self):
        with pytest.raises(ValidationError):
            ScoringConfig(parameters=dict(profile="typo"))

    def test_invalid_weight_raises_ValidationError(self):
        with pytest.raises(ValidationError):
            WeightedNode("a", weight=-1)

    def test_divergence_is_caught_as_ScoringTreeError_and_keeps_its_scores(self):
        config = ScoringConfig(parameters=dict(profile="exponential"))
        metric = Metric("test", bounds=(None, 0), transform=lambda x: x)
        data = pd.Series([-2, 0])
        with pytest.raises(ScoringTreeError) as error:
            score.compute_leaf_scores(data, metric, config=config)
        assert isinstance(error.value, ConvergenceError)
        assert len(error.value.scores) == len(data)

    def test_errors_can_be_pickled(self):
        for error in (ValidationError("invalid"), ScoringTreeError("base")):
            assert str(pickle.loads(pickle.dumps(error))) == str(error)
        restored = pickle.loads(
            pickle.dumps(ConvergenceError("diverged", pd.Series([0.5])))
        )
        assert isinstance(restored, ConvergenceError)
        assert restored.scores.tolist() == [0.5]

    def test_errors_are_exported_at_the_top_level(self):
        import scoringtree

        assert scoringtree.ValidationError is ValidationError
        assert scoringtree.ScoringTreeError is ScoringTreeError
        assert scoringtree.ConvergenceError is ConvergenceError


class TestLeavesHaveTheSameLength:
    def _tree(self, lengths):
        root = bash_to_tree("a/{b,c}")
        for child, n in zip(root.children, lengths, strict=True):
            child.data = [-float(i + 1) for i in range(n)]
            child.data_type = "MB"
        return root

    def test_different_lengths_raise_ValidationError(self):
        with pytest.raises(ValidationError, match="same length"):
            score.compute_scores(self._tree([3, 4]))

    def test_different_ensemble_lengths_raise_ValidationError(self):
        with pytest.raises(ValidationError, match="scaling ensemble.*same length"):
            score.compute_scores(self._tree([3, 3]), scale_ensemble=self._tree([5, 6]))

    def test_ensemble_may_be_longer_than_the_data(self):
        result = score.compute_scores(
            self._tree([3, 3]), scale_ensemble=self._tree([5, 5])
        )
        assert len(result.data) == 3


class TestLeafScoresInputs:
    VALUES = [-1.0, -2.0, -3.0]

    @pytest.mark.parametrize(
        "convert",
        [pd.Series, np.array, list, tuple],
        ids=["Series", "ndarray", "list", "tuple"],
    )
    def test_any_ordered_one_dimensional_collection_gives_a_Series(self, convert):
        expected = score.compute_leaf_scores(pd.Series(self.VALUES), Metric("MB"))
        actual = score.compute_leaf_scores(convert(self.VALUES), Metric("MB"))
        assert isinstance(actual, pd.Series)
        pd.testing.assert_series_equal(actual, expected)

    def test_scale_ensemble_accepts_the_same_inputs(self):
        actual = score.compute_leaf_scores(
            np.array(self.VALUES), Metric("MB"), scale_ensemble=[-1.0, -2.0, -4.0]
        )
        assert isinstance(actual, pd.Series)

    def test_a_set_is_refused(self):
        with pytest.raises(TypeError, match="ordered one-dimensional"):
            score.compute_leaf_scores(set(self.VALUES), Metric("MB"))

    def test_scores_of_a_tree_are_Series_on_every_node(self):
        root = bash_to_tree("a/{b,c}")
        for child in root.children:
            child.data = np.array(self.VALUES)
            child.data_type = "MB"
        scored = score.compute_scores(root)
        for node in (scored, *scored.children):
            assert isinstance(node.data, pd.Series)

    def test_no_data_is_refused(self):
        with pytest.raises(ValidationError, match="no data"):
            score.compute_leaf_scores(None, Metric("MB"))


class TestAggregatedScoresStayInRange:
    def test_rounding_of_the_relative_weights_cannot_exceed_1(self):
        # Found by random search: these relative weights add up to 1.0000000000000002
        weights = [
            8.165827100667013,
            3.325787499389463,
            3.2811233408627394,
            7.571370077066449,
            9.790644480897626,
            9.690071660658997,
        ]
        root = bash_to_tree("r/{a,b,c,d,e,f}")
        for child, weight in zip(root.children, weights, strict=True):
            child.weight = weight
            child.data = [0.0]  # perfect: every leaf scores exactly 1
            child.data_type = "MB"
        result = score.compute_scores(root, on_perfect="one")
        assert all(child.data.tolist() == [1.0] for child in result.children)
        assert result.data.tolist() == [1.0]

    def test_huge_weights_do_not_zero_the_scores(self):
        root = bash_to_tree("r/{a,b}")
        for child in root.children:
            child.weight = 1e308
            child.data = [-1.0, -2.0]
            child.data_type = "MB"
        result = score.compute_scores(root)
        assert result.data.tolist() == pytest.approx(result.children[0].data.tolist())


class TestUnusableValues:
    MB = Metric("MB")

    @pytest.mark.parametrize(
        "data",
        [
            [1 + 5j, 2 + 0j],
            [True, False],
            ["a", "b"],
            pd.Series(pd.to_datetime(["2020-01-01"])),
        ],
        ids=["complex", "bool", "str", "datetime"],
    )
    def test_data_which_are_not_real_numbers_raise_ValidationError(self, data):
        with pytest.raises(ValidationError, match="real numbers"):
            score.compute_leaf_scores(data, self.MB)
        with pytest.raises(ValidationError, match="real numbers"):
            score.compute_leaf_scores([1.0, 2.0], self.MB, scale_ensemble=data)

    def test_a_transform_which_fails_names_the_metric(self):
        metric = Metric("inverse", transform="lambda x: -1 / x")
        with pytest.raises(ValidationError, match="inverse.*ZeroDivisionError"):
            score.compute_leaf_scores([1.0, 0.0], metric)

    def test_a_failing_transform_names_the_leaf_in_a_tree(self):
        config = ScoringConfig(
            metrics={"inverse": Metric("inverse", transform=lambda x: -1 / x)}
        )
        root = bash_to_tree("a/{b,c}")
        for child in root.children:
            child.data = [1.0, 0.0]
            child.data_type = "inverse"
        with pytest.raises(ValidationError, match="/a/b"):
            score.compute_scores(root, config=config)

    @pytest.mark.parametrize(
        "data",
        [[1.5e308, -1.5e308, 1e308], [5e-324, 0.0, 5e-324], [-1e308, -1e308, -1e308]],
    )
    @pytest.mark.parametrize("profile", ["linear", "cubic", "exponential"])
    def test_values_which_break_the_scale_factor_are_refused(self, data, profile):
        config = ScoringConfig(parameters=dict(profile=profile))
        with pytest.raises(ValidationError, match="scale factor"):
            score.compute_leaf_scores(data, self.MB, config=config)

    def test_large_values_whose_average_is_finite_still_work(self):
        result = score.compute_leaf_scores([-1e300, -2e300, -3e300], self.MB)
        assert result.between(0, 1).all()


class TestScaleEnsembleLookup:
    def _tree(self, root_name, values):
        root = bash_to_tree(f"{root_name}/{{a/{{x,y}},b}}")
        for leaf in root.leaves:
            leaf.data = values
            leaf.data_type = "MB"
        return root

    def test_a_standalone_ensemble_rooted_at_the_subtree(self):
        tree = self._tree("r", [-1.0, -2.0, -3.0])
        ensemble = self._tree("r", [-1.0, -2.0, -4.0])
        sub = ensemble.children[0]
        sub.parent = None  # the ensemble of the subtree alone
        expected = score.compute_scores(tree.children[0], scale_ensemble=sub)
        assert expected.name == "a"

    def test_an_ensemble_with_another_root_name(self):
        tree = self._tree("r", [-1.0, -2.0, -3.0])
        ensemble = self._tree("other", [-1.0, -2.0, -4.0])
        renamed = score.compute_scores(tree, scale_ensemble=ensemble)
        same = score.compute_scores(
            tree, scale_ensemble=self._tree("r", [-1.0, -2.0, -4.0])
        )
        pd.testing.assert_series_equal(renamed.data, same.data)

    def test_the_ensemble_of_a_whole_tree_serves_one_of_its_subtrees(self):
        tree = self._tree("r", [-1.0, -2.0, -3.0])
        ensemble = self._tree("r", [-1.0, -2.0, -4.0])
        result = score.compute_scores(tree.children[0], scale_ensemble=ensemble)
        assert result.parent is None

    def test_a_leaf_missing_from_the_ensemble_is_a_ValidationError(self):
        tree = self._tree("r", [-1.0, -2.0, -3.0])
        ensemble = bash_to_tree("r/a/x")
        with pytest.raises(ValidationError, match="scaling ensemble data"):
            score.compute_scores(tree, scale_ensemble=ensemble)


class TestScaleEnsembleIsMatchedByPosition:
    CONFIG = ScoringConfig(parameters=dict(profile="linear"))

    def _setup(self):
        tree = bash_to_tree("a/{b/{x,y},x}")
        for leaf in tree.leaves:
            leaf.data = [-1.0, -2.0]
            leaf.data_type = "MB"
        ensemble = tree.copy()
        values = {
            "/a/b/x": [-10.0, -20.0],
            "/a/b/y": [-10.0, -20.0],
            "/a/x": [-1000.0, -2000.0],
        }
        for leaf in ensemble.leaves:
            leaf.data = values[leaf.path_name]
        return tree, ensemble

    def test_a_homonymous_leaf_elsewhere_is_never_used(self):
        tree, ensemble = self._setup()
        result = score.compute_scores(
            tree.children[0], scale_ensemble=ensemble, config=self.CONFIG
        )
        x, y = result.children
        assert x.data.tolist() == pytest.approx(y.data.tolist())

    def test_a_leaf_can_be_scored_on_the_ensemble_of_the_whole_tree(self):
        tree, ensemble = self._setup()
        leaf = tree.children[1]
        result = score.compute_scores(leaf, scale_ensemble=ensemble, config=self.CONFIG)
        assert result.data is not None

    def test_a_subtree_ensemble_does_not_reach_outside_itself(self):
        from bigtree import find_full_path

        tree, ensemble = self._setup()
        other = find_full_path(ensemble, "a/x")
        with pytest.raises(ValidationError, match="scaling ensemble data"):
            score.compute_scores(tree.children[0], scale_ensemble=other)

    def test_the_node_found_must_be_a_leaf(self):
        tree = bash_to_tree("a/b")
        tree.children[0].data = [-1.0, -2.0]
        tree.children[0].data_type = "MB"
        ensemble = bash_to_tree("a/b/c")
        ensemble.children[0].data = [-1.0, -2.0]
        with pytest.raises(ValidationError, match="scaling ensemble data"):
            score.compute_scores(tree, scale_ensemble=ensemble)


class TestUnusualNames:
    def test_a_name_containing_the_separator_is_scored(self):
        root = WeightedNode("r")
        for name in ("x/y", "z"):
            WeightedNode(name, parent=root, data=[-1.0, -2.0], data_type="MB")
        result = score.compute_scores(root)
        assert [child.name for child in result.children] == ["x/y", "z"]
        assert result.data.between(0, 1).all()

    def test_the_same_name_may_repeat_under_different_parents(self):
        root = bash_to_tree("r/{a/x,b/x}")
        for leaf in root.leaves:
            leaf.data = [-1.0, -3.0]
            leaf.data_type = "MB"
        result = score.compute_scores(root)
        assert len(list(result.leaves)) == 2


class TestSmallResultDetails:
    @pytest.mark.parametrize("profile", ["linear", "cubic", "exponential"])
    def test_the_scores_are_unnamed_whatever_the_profile(self, profile):
        config = ScoringConfig(parameters=dict(profile=profile))
        data = pd.Series([-1.0, -2.0, -3.0, -4.0], name="foo")
        assert score.compute_leaf_scores(data, Metric("MB"), config=config).name is None

    def test_the_perfect_path_is_unnamed_too(self):
        data = pd.Series([0.0, 0.0], name="foo")
        result = score.compute_leaf_scores(data, Metric("MB"), on_perfect="one")
        assert result.name is None

    def test_the_error_names_the_scale_ensemble_when_it_is_at_fault(self):
        metric = Metric("L", bounds=(0, None), transform="lambda x: -abs(np.log(x))")
        with np.errstate(divide="ignore"):
            with pytest.raises(ValidationError, match=r"scale_ensemble \[0.0, 2.0\]"):
                score.compute_leaf_scores([1.5, 2.0], metric, scale_ensemble=[0.0, 2.0])

    def test_the_error_names_the_data_when_it_is_at_fault(self):
        metric = Metric("L", bounds=(0, None), transform="lambda x: -abs(np.log(x))")
        with np.errstate(divide="ignore"):
            with pytest.raises(ValidationError, match=r"data \[0.0, 2.0\]"):
                score.compute_leaf_scores([0.0, 2.0], metric, scale_ensemble=[1.5, 2.0])


class TestWrongArgumentTypes:
    def test_a_metric_name_is_not_a_metric(self):
        with pytest.raises(TypeError, match="must be a Metric"):
            score.compute_leaf_scores([-1.0, -2.0], "MB")

    def test_a_plain_bigtree_node_is_not_a_scorable_tree(self):
        from bigtree import Node

        with pytest.raises(TypeError, match="WeightedNode"):
            score.compute_scores(Node("a"))

    def test_the_ensemble_must_be_a_tree_too(self):
        root = bash_to_tree("a/b")
        with pytest.raises(TypeError, match="scale_ensemble"):
            score.compute_scores(root, scale_ensemble=[-1.0])
