# scoringtree

[![CI](https://github.com/DesmetQuentin/scoringtree/actions/workflows/ci.yml/badge.svg?branch=master)](https://github.com/DesmetQuentin/scoringtree/actions/workflows/ci.yml)
[![Coverage](https://img.shields.io/badge/coverage-100%25-brightgreen)](https://github.com/DesmetQuentin/scoringtree/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/scoringtree)](https://pypi.org/project/scoringtree/)
[![Python versions](https://img.shields.io/pypi/pyversions/scoringtree)](https://pypi.org/project/scoringtree/)

Score computation with tree-structured data for Python.

Evaluating a model or a system often produces many metrics, over many variables, regions or periods. scoringtree organizes them in a weighted tree, turns the results on each leaf into scores between 0 and 1 (1 is best), and aggregates them up to the root. You get one score per node, from the finest detail to the overall result.

## Installation

```bash
pip install scoringtree
```

To build trees from [Polars](https://pola.rs/) DataFrames, install the `polars` extra:

```bash
pip install "scoringtree[polars]"
```

With [uv](https://docs.astral.sh/uv/), use `uv add scoringtree` or `uv add "scoringtree[polars]"`.

scoringtree requires Python 3.11 or later.

## Quickstart

```python
import numpy as np
import pandas as pd

import scoringtree as st

# 1. Build the aggregation tree, here with brace expansion
tree = st.bash_to_tree(
    "Total/{Variability/{Region1,Region2}/{CC,NSD},Mean/{DJF,JJA}/MB}"
)

# 2. Assign weights (siblings are either all weighted or all unweighted)
st.set_children_weights(tree, dict(Variability=2, Mean=1))
st.set_weight_by_name(tree, dict(CC=1, NSD=2))
st.set_weight_by_name(tree, dict(DJF=3, JJA=1))
tree.show()
print(st.contrib_by_depth(tree, depth=2))  # share of each child of the root

# 3. Give each leaf its evaluation results and the name of its metric
rng = np.random.default_rng(0)
fake_results = {
    "CC": lambda: rng.uniform(0.5, 1.0, 30),
    "NSD": lambda: rng.uniform(0.7, 1.3, 30),
    "MB": lambda: rng.normal(0.0, 5.0, 30),
}
for leaf in tree.leaves:
    leaf.data = pd.Series(fake_results[leaf.name]())  # replace with your own
    leaf.data_type = leaf.name

# 4. Compute the scores of every node
scores = st.compute_scores(tree)
scores.show()
print(scores.data)  # one overall score per sample
```

All leaves hold series of the same length (30 here, for instance 30 models or experiments), and each node gets a series of scores of that length.

Trees can also be read from a file or a directory, or built from lists, dictionaries, DataFrames and Newick strings. A longer walkthrough is in [`example/example.py`](https://github.com/DesmetQuentin/scoringtree/blob/master/example/example.py).

## Configuration

Out of the box, scoringtree uses the `cubic` scoring profile (`linear` and `exponential` are also available) and knows three metrics:

| Name  | Metric                         | Ideal value |
| ----- | ------------------------------ | ----------- |
| `CC`  | Correlation coefficient        | 1           |
| `NSD` | Normalized standard deviation  | 1           |
| `MB`  | Mean bias                      | 0           |

Change the parameters or add metrics with `configure_scoring`:

```python
st.configure_scoring(
    parameters={"profile": "linear"},
    metrics={"RMSE": {"bounds": [0, None], "transform": "lambda x: -x"}},
)
st.configure_scoring(reset=True)  # back to the defaults
```

The same settings can be read from a YAML file with `st.configure_scoring("config.yaml")`:

```yaml
config:
  profile: cubic
  cubic_steepness: 50

metrics:
  RMSE:
    bounds: [0, null]  # null if unbounded
    transform: "lambda x: -x"
```

A metric's `transform` maps its values so that the result is never positive, increases with performance, and is 0 for a perfect value. Expressions written as strings are limited to a safe subset of Python: arithmetic, comparisons, conditionals and a selection of built-in and NumPy functions.

`configure_scoring` changes the default configuration. To keep it untouched, pass your own to a single call:

```python
config = st.ScoringConfig(parameters={"profile": "linear"})
scores = st.compute_scores(tree, config=config)
```

## Errors

The errors raised on purpose by scoringtree derive from `ScoringTreeError`: `ValidationError` (also a `ValueError`) for invalid input, and `ConvergenceError` (also a `RuntimeError`) when the exponential profile does not converge. Wrong argument types raise a plain `TypeError`.

## Acknowledgments

scoringtree is built on [bigtree](https://github.com/kayjan/bigtree) by Kay Jan. Its trees are bigtree trees: `WeightedNode` extends bigtree's `Node`, and most tree constructors wrap bigtree's own. For everything about navigating, searching and modifying trees, see the [bigtree documentation](https://bigtree.readthedocs.io).

## Links

- [Documentation](https://desmetquentin.github.io/scoringtree/)
- [Changelog](https://github.com/DesmetQuentin/scoringtree/blob/master/CHANGELOG.md)
- [Issue tracker](https://github.com/DesmetQuentin/scoringtree/issues)
- [MIT license](https://github.com/DesmetQuentin/scoringtree/blob/master/LICENSE)
