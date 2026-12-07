# Configuration

A [`ScoringConfig`][scoringtree.ScoringConfig] holds the parameters of the scoring profiles and the available metrics.

## Default or per call

[`configure_scoring`][scoringtree.configure_scoring] replaces the default configuration, which `compute_scores` and `compute_leaf_scores` use when they get none:

```python
import scoringtree as st

st.configure_scoring(parameters={"profile": "linear"})
assert st.get_default_config().parameters["profile"] == "linear"

st.configure_scoring(reset=True)  # back to the defaults
```

Successive calls add up, unless `reset=True`. A call which raises an error changes nothing.

To leave the default untouched, build your own configuration and pass it to the call:

```python
config = st.ScoringConfig(parameters={"profile": "linear"})
scores = st.compute_leaf_scores([0.9, 0.7, 0.8], config.metrics["CC"], config=config)
```

A `ScoringConfig` is immutable. `replace` returns a modified copy:

```python
steeper = config.replace(parameters={"profile": "cubic", "cubic_steepness": 80})
```

## Parameters

| Parameter             | Default                         | Allowed values                                                                    |
| --------------------- | ------------------------------- | --------------------------------------------------------------------------------- |
| `profile`             | `"cubic"`                       | `"linear"`, `"cubic"` or `"exponential"`.                                         |
| `tolerance_parameter` | `0`                             | From 0 (included) to 1 (excluded).                                                |
| `cubic_steepness`     | `50`                            | From 0 to 100. Used by the cubic profile.                                         |
| `exp_beta_bounds`     | `(1, 30)`                       | A pair `(low, high)` with `1 <= low < high`.                                      |
| `exp_beta_increments` | `(1, 0.1, 0.01)`                | Positive steps in decreasing order, the first at most half the width of the bounds. |
| `exp_tuning_metric`   | `"lambda score: np.std(score)"` | A function of the scores obtained with one `beta`, returning a number.            |
| `exp_metric_target`   | `"lambda metric: max(metric)"`  | A function of the list of those numbers, returning one of them.                   |

The `exp_*` parameters are only used by the exponential profile. See [Scoring profiles](concepts.md#scoring-profiles) for what they do.

!!! warning "Tolerance makes scores depend on the batch"
    A nonzero `tolerance_parameter` is computed from the best value of the data being scored, even with a scaling ensemble. The same value can then get different scores in different batches.

## Custom metrics

Pass metrics by name, as [`Metric`][scoringtree.Metric] objects or as dictionaries of their `bounds` and `transform`:

```python
st.configure_scoring(
    metrics={
        "RMSE": {"bounds": [0, None], "transform": "lambda x: -x"},
        "RATIO": st.Metric(
            name="RATIO", bounds=(0, None), transform="lambda x: -abs(np.log(x))"
        ),
    }
)
st.configure_scoring(reset=True)
```

A metric with the name of a built-in one (`CC`, `NSD` or `MB`) replaces it. `bounds` defaults to no limit, and `transform` to `"lambda x: -abs(x)"`.

The transform must return 0 for a perfect value, negative values otherwise, and increase with performance. scoringtree checks the sign of the results, not the monotonicity.

## YAML files

`ScoringConfig` and `configure_scoring` accept the path of a YAML file with two optional sections:

```yaml
config:
  profile: exponential
  exp_beta_bounds: [1, 50]

metrics:
  RMSE:
    bounds: [0, null]  # null if unbounded
    transform: "lambda x: -x"
```

```python
from pathlib import Path

Path("config.yaml").write_text(
    'config:\n  profile: linear\nmetrics:\n  RMSE:\n    transform: "lambda x: -x"\n',
    encoding="utf-8",
)
config = st.ScoringConfig("config.yaml")
```

Arguments given along with a file (`parameters`, `metrics`) override it. Unknown sections, parameters and metric keys are refused.

!!! tip "Scientific notation"
    YAML reads `1e-3` as a string. Write `1.0e-3`.

## Expressions

The transforms and the two functions of the exponential profile can be Python callables. They can also be strings, which a YAML file needs. A string is either a `lambda` or the name of an allowed NumPy function, such as `"np.std"`.

Strings are not arbitrary code. Only this subset is accepted:

- the arguments of the lambda;
- numbers, `True`, `False` and `None`;
- arithmetic, comparisons, boolean and conditional expressions, tuples and lists;
- the built-in functions `abs`, `float`, `len`, `max`, `min` and `sum`;
- the NumPy functions, written `np.<name>`: `abs`, `clip`, `exp`, `log`, `log10`, `log1p`, `max`, `maximum`, `mean`, `median`, `min`, `minimum`, `percentile`, `power`, `ptp`, `quantile`, `sign`, `sqrt`, `square`, `std`, `sum` and `var`.

Anything else (imports, attribute access, other calls, strings...) raises a [`ValidationError`][scoringtree.ValidationError]. This prevents running code from a configuration file, but not a deliberately expensive expression, such as a huge power.

## Pickling

A configuration can be sent to other processes when its transforms and functions are strings or functions defined at the top level of a module. Python lambdas cannot be pickled.
