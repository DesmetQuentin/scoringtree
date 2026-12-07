import pickle
from pathlib import Path

import numpy as np
import pytest
import yaml

from scoringtree import Metric, configure_scoring
from scoringtree.score._expression import compile_expression

EXAMPLE_YAML = Path(__file__).parents[2] / "example" / "config_metrics.yaml"


@pytest.mark.parametrize(
    "text, argument, expected",
    [
        ("lambda x: -abs(x - 1)", 3.0, -2.0),
        ("lambda x: x - 1", 0.5, -0.5),
        ("lambda x: -x ** 2", 2.0, -4.0),
        ("lambda x: -x if x > 0 and x < 10 else 0", 2.0, -2.0),
        ("lambda x: -np.log1p(np.abs(x))", 0.0, 0.0),
        ("lambda x: np.clip(x, None, 0)", 5.0, 0.0),
        ("lambda s: np.std(s, ddof=0)", [1.0, 1.0], 0.0),
        ("lambda m: max(m)", [1.0, 3.0], 3.0),
        ("lambda s: sum(s) / len(s)", [1.0, 3.0], 2.0),
        ("np.std", [2.0, 2.0], 0.0),
        ("lambda s: max(s, key=np.abs)", [-3.0, 1.0], -3.0),
    ],
)
def test_allowed_expressions(text, argument, expected):
    assert compile_expression(text)(argument) == pytest.approx(expected)


@pytest.mark.parametrize(
    "text",
    [
        "__import__('os').system('echo unsafe')",
        "lambda x: __import__('os')",
        "lambda x: open('file')",
        "lambda x: eval('1')",
        "lambda x: ().__class__",
        "lambda x: x.__class__",
        "lambda x: np.load(x)",
        "lambda x: np.random.rand()",
        "lambda x: np",
        "lambda x: y",
        "lambda x: x[0]",
        "lambda x: [v for v in x]",
        "lambda x: 'text'",
        "lambda x=1: x",
        "lambda *x: x",
        "lambda x: (lambda y: y)(x)",
        "lambda x: x(1)",
        "lambda x: abs(*x)",
        "lambda np: np.load",
        "lambda x: (y := x)",
        "1 + 1",
        "np.negative",
        "lambda x: abs(**x)",
        "lambda __x: __x",
        "labda x: x",
        "",
    ],
)
def test_rejected_expressions(text):
    with pytest.raises(ValueError):
        compile_expression(text)


def test_numpy_warnings_still_work():
    with pytest.warns(RuntimeWarning):
        assert compile_expression("lambda x: np.log(x)")(0.0) == -np.inf


def test_metric_refuses_arbitrary_code():
    with pytest.raises(ValueError, match="transform"):
        Metric("m", transform="lambda x: __import__('os')")


@pytest.mark.parametrize("key", ["exp_tuning_metric", "exp_metric_target"])
def test_configuration_refuses_arbitrary_code(key):
    with pytest.raises(ValueError, match=key):
        configure_scoring(parameters={key: "lambda x: __import__('os')"}, reset=True)


def test_example_configuration_strings_behave_as_plain_python():
    content = yaml.safe_load(EXAMPLE_YAML.read_text(encoding="utf-8"))
    for spec in content["metrics"].values():
        text = spec["transform"]
        for x in [-0.5, 0.0, 0.7, 2.0]:
            assert compile_expression(text)(x) == eval(text)(x)
    sample = [0.1, 0.4, 0.2]
    for key in ["exp_tuning_metric", "exp_metric_target"]:
        text = content["config"][key]
        assert compile_expression(text)(sample) == eval(text, {"np": np})(sample)
    configure_scoring(str(EXAMPLE_YAML), reset=True)


class TestExpression:
    @pytest.mark.parametrize(
        "text, argument",
        [("lambda x: -abs(x - 1)", 3.0), ("np.std", [1.0, 3.0])],
    )
    def test_survives_pickling(self, text, argument):
        expression = compile_expression(text)
        restored = pickle.loads(pickle.dumps(expression))
        assert restored == expression
        assert restored(argument) == expression(argument)

    def test_pickling_checks_the_text_again(self):
        # What is unpickled goes through compile_expression, not through eval alone
        data = pickle.dumps(compile_expression("lambda x: x"))
        assert b"compile_expression" in data

    def test_equality_follows_the_text(self):
        assert compile_expression("lambda x: x") == compile_expression("  lambda x: x ")
        assert compile_expression("lambda x: x") != compile_expression("lambda x: -x")
        assert compile_expression("lambda x: x") != "lambda x: x"
        assert (
            len({compile_expression("lambda x: x"), compile_expression("lambda x: x")})
            == 1
        )

    def test_repr_shows_the_text(self):
        assert repr(compile_expression("lambda x: -x")) == "Expression('lambda x: -x')"
