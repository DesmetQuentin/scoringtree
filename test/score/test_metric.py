import pytest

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
                metric.Metric(**kwargs)

    def test_valid_data_two_bounds(self):
        m = metric.Metric(bounds=(1, 2))
        assert m.valid_data(1)
        assert m.valid_data(2)
        assert m.valid_data(1.5)
        assert not m.valid_data(0)
        assert not m.valid_data(3)

    def test_valid_data_lower_bound(self):
        m = metric.Metric(bounds=(1, None))
        assert m.valid_data(1)
        assert m.valid_data(2)
        assert m.valid_data(1.5)
        assert not m.valid_data(0)
        assert m.valid_data(3)

    def test_valid_data_upper_bound(self):
        m = metric.Metric(bounds=(None, 2))
        assert m.valid_data(1)
        assert m.valid_data(2)
        assert m.valid_data(1.5)
        assert m.valid_data(0)
        assert not m.valid_data(3)

    def test_valid_data_no_bound(self):
        m = metric.Metric(bounds=(None, None))
        assert m.valid_data(1)
        assert m.valid_data(2)
        assert m.valid_data(1.5)
        assert m.valid_data(0)
        assert m.valid_data(3)

    @pytest.mark.xfail(strict=True, reason="bug: a bound equal to 0 is ignored")
    def test_valid_data_zero_lower_bound(self):
        m = metric.Metric(bounds=(0, None))
        assert m.valid_data(0)
        assert not m.valid_data(-5)

    @pytest.mark.xfail(strict=True, reason="bug: a bound equal to 0 is ignored")
    def test_valid_data_zero_upper_bound(self):
        m = metric.Metric(bounds=(None, 0))
        assert m.valid_data(0)
        assert not m.valid_data(5)
