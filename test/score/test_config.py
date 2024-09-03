import pytest

from scoringtree.score import configure


class TestScoreConfig:
    def test_exponential(self):
        config = dict(profile="exponential")
        configure(config=config)

    def test_cubic(self):
        config = dict(profile="cubic")
        configure(config=config)

    def test_linear(self):
        config = dict(profile="linear")
        configure(config=config)

    def test_eval_exptuningmetric(self):
        config = dict(profile="exponential", exp_tuning_metric="lambda E: np.std(E)")
        configure(config=config)

    def test_eval_expmetrictarget(self):
        config = dict(profile="exponential", exp_metric_target="lambda std: max(std)")
        configure(config=config)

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
                ValueError,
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
                ValueError,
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
                configure(config=config)
