import dataclasses
import pickle

import pytest

from scoringtree import errors
from scoringtree.score import metric


class TestMetric:
    def test_metric_errors(self):
        metric_error = [
            (
                dict(
                    bounds=(1, 2, 3),
                ),
                ValueError,
            ),
            (
                dict(
                    bounds=(2, 1),
                ),
                ValueError,
            ),
            (
                dict(
                    transform="labda x: -abs(x)",
                ),
                ValueError,
            ),
            (
                dict(
                    transform=3,
                ),
                TypeError,
            ),
        ]
        for kwargs, error in metric_error:
            with pytest.raises(error):
                metric.Metric("m", **kwargs)

    def test_valid_data_two_bounds(self):
        m = metric.Metric("m", bounds=(1, 2))
        assert m.valid_data(1)
        assert m.valid_data(2)
        assert m.valid_data(1.5)
        assert not m.valid_data(0)
        assert not m.valid_data(3)

    def test_valid_data_lower_bound(self):
        m = metric.Metric("m", bounds=(1, None))
        assert m.valid_data(1)
        assert m.valid_data(2)
        assert m.valid_data(1.5)
        assert not m.valid_data(0)
        assert m.valid_data(3)

    def test_valid_data_upper_bound(self):
        m = metric.Metric("m", bounds=(None, 2))
        assert m.valid_data(1)
        assert m.valid_data(2)
        assert m.valid_data(1.5)
        assert m.valid_data(0)
        assert not m.valid_data(3)

    def test_valid_data_no_bound(self):
        m = metric.Metric("m", bounds=(None, None))
        assert m.valid_data(1)
        assert m.valid_data(2)
        assert m.valid_data(1.5)
        assert m.valid_data(0)
        assert m.valid_data(3)

    def test_valid_data_zero_lower_bound(self):
        m = metric.Metric("m", bounds=(0, None))
        assert m.valid_data(0)
        assert not m.valid_data(-5)

    def test_valid_data_zero_upper_bound(self):
        m = metric.Metric("m", bounds=(None, 0))
        assert m.valid_data(0)
        assert not m.valid_data(5)

    def test_string_transform_can_use_numpy(self):
        m = metric.Metric("m", transform="lambda x: -np.abs(x)")
        assert m.transform(2.0) == -2.0


class TestMetricIsImmutableAndChecked:
    def test_attributes_cannot_be_reassigned(self):
        m = metric.Metric("m", bounds=(0, None))
        with pytest.raises(dataclasses.FrozenInstanceError):
            m.bounds = (None, None)
        with pytest.raises(dataclasses.FrozenInstanceError):
            m.transform = lambda x: x

    def test_name_is_required(self):
        with pytest.raises(TypeError):
            metric.Metric()

    @pytest.mark.parametrize("name, error", [("", ValueError), (3, TypeError)])
    def test_invalid_name(self, name, error):
        with pytest.raises(error, match="name"):
            metric.Metric(name)

    @pytest.mark.parametrize(
        "bounds, error",
        [
            ((float("nan"), 1), ValueError),
            ((0, float("nan")), ValueError),
            (("a", 1), TypeError),
            ((True, 3), TypeError),
            (0, ValueError),
            (None, ValueError),
        ],
    )
    def test_invalid_bounds(self, bounds, error):
        with pytest.raises(error, match="bounds"):
            metric.Metric("m", bounds=bounds)

    def test_infinite_bounds_are_accepted(self):
        m = metric.Metric("m", bounds=(-float("inf"), float("inf")))
        assert m.valid_data(1e300)

    def test_bounds_given_as_a_list_become_a_tuple(self):
        assert metric.Metric("m", bounds=[0, 1]).bounds == (0, 1)

    def test_string_transform_is_compiled(self):
        m = metric.Metric("m", transform="lambda x: -abs(x - 1)")
        assert m.standardize(3) == -2
        assert m.transform(3) == -2

    def test_callable_transform_is_kept(self):
        def transform(x):
            return -x

        assert metric.Metric("m", transform=transform).transform is transform

    def test_default_transform_is_minus_the_absolute_value(self):
        assert metric.Metric("m").standardize(-4) == -4
        assert metric.Metric("m").standardize(4) == -4

    def test_equality_and_hash_follow_the_fields(self):
        first = metric.Metric("m", bounds=(0, 1), transform="lambda x: -x")
        second = metric.Metric("m", bounds=[0, 1], transform="lambda x: -x")
        assert first == second
        assert hash(first) == hash(second)
        assert first != metric.Metric("m", bounds=(0, 2), transform="lambda x: -x")

    def test_representation_shows_the_fields(self):
        text = repr(metric.Metric("MB", transform="lambda x: -abs(x)"))
        assert "name='MB'" in text
        assert "lambda x: -abs(x)" in text

    def test_survives_pickling_with_a_string_transform(self):
        m = metric.Metric("m", bounds=(0, None), transform="lambda x: -abs(x - 1)")
        restored = pickle.loads(pickle.dumps(m))
        assert restored == m
        assert restored.standardize(3) == -2

    def test_lambda_transform_cannot_be_pickled(self):
        with pytest.raises((pickle.PicklingError, AttributeError)):
            pickle.dumps(metric.Metric("m", transform=lambda x: -abs(x)))


class TestBoundsWithoutAnyValidValue:
    @pytest.mark.parametrize(
        "bounds",
        [(float("inf"), None), (None, float("-inf")), (float("inf"), float("inf"))],
    )
    def test_refused(self, bounds):
        with pytest.raises(errors.ValidationError):
            metric.Metric("B", bounds=bounds)

    @pytest.mark.parametrize(
        "bounds",
        [(float("-inf"), float("inf")), (None, float("inf")), (float("-inf"), None)],
    )
    def test_infinite_bounds_which_leave_room_are_fine(self, bounds):
        assert metric.Metric("B", bounds=bounds).valid_data(0.0)


class TestTransformIsAlwaysCallable:
    def test_a_string_becomes_a_callable(self):
        m = metric.Metric("Y", transform="lambda x: -abs(x)")
        assert callable(m.transform)
        assert m.transform(3.0) == -3.0
        assert m.standardize(-2.0) == -2.0

    def test_a_callable_is_kept(self):
        def transform(x):
            return -abs(x)

        assert metric.Metric("Y", transform=transform).transform is transform

    def test_spacing_does_not_make_two_metrics_different(self):
        first = metric.Metric("Y", transform="lambda x: -abs(x)")
        second = metric.Metric("Y", transform="lambda x:-abs( x )")
        assert first == second
        assert hash(first) == hash(second)

    def test_different_expressions_stay_different(self):
        assert metric.Metric("Y", transform="lambda x: -abs(x)") != metric.Metric(
            "Y", transform="lambda x: -x**2"
        )

    def test_positional_arguments_and_defaults_still_work(self):
        m = metric.Metric("Y", (0, 1))
        assert m.bounds == (0, 1)
        assert m.transform(2.0) == -2.0
        assert metric.Metric("Y", [0, 1]).bounds == (0, 1)

    def test_replace_keeps_working(self):
        replaced = dataclasses.replace(metric.Metric("Y"), bounds=(0, 1))
        assert replaced.bounds == (0, 1)
        assert callable(replaced.transform)

    def test_pickling_keeps_equality(self):
        original = metric.Metric("Y", (0, 1), "lambda x: -abs(x)")
        assert pickle.loads(pickle.dumps(original)) == original
