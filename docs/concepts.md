# Concepts

## Trees

A scoring tree is made of [`WeightedNode`][scoringtree.WeightedNode] objects, which are [bigtree](https://bigtree.readthedocs.io) nodes with three more attributes:

| Attribute   | Meaning                                       |
| ----------- | --------------------------------------------- |
| `weight`    | How much the node counts among its siblings.  |
| `data`      | A one-dimensional pandas Series, or `None`.   |
| `data_type` | The name of the metric which scores the data. |

Only the leaves need data. Their values are the results of your evaluation, and position `i` (or index label `i`) means the same candidate in every leaf.

## Weights

A weight is a finite, strictly positive number, or `None`. Only the ratios between siblings matter, so any unit works as long as siblings share it. Siblings are either all weighted or all unweighted. Mixing the two raises a [`ValidationError`][scoringtree.ValidationError] when the weights are used.

Two derived values can be read from any node:

- `rweight`, the share of the node among its siblings. Unweighted siblings share equally, and an only child has a share of 1.
- `compound_rweight`, the share of the node in the whole tree: the product of the `rweight` of the node and of its ancestors.

```python
import scoringtree as st

tree = st.bash_to_tree("Total/{A/{x,y},B}")
st.set_children_weights(tree, dict(A=3, B=1))
x = tree.children[0].children[0]
assert x.rweight == 0.5
assert x.compound_rweight == 0.375  # 0.75 * 0.5
```

The `contrib_by_*` functions sum these shares by child, depth or name: see [Analysis and search](api/analysis.md).

## Metrics

A [`Metric`][scoringtree.Metric] tells scoringtree how to read raw values. It has a name, optional bounds outside which values are refused, and a **transform** into *standardized* values, which must:

- be 0 or negative,
- increase with performance,
- be 0 for a perfect value.

Three metrics are built in:

| Name  | Metric                        | Bounds         | Transform     |
| ----- | ----------------------------- | -------------- | ------------- |
| `CC`  | Correlation coefficient       | -1 to 1        | `x - 1`       |
| `NSD` | Normalized standard deviation | 0 and above    | `-abs(x - 1)` |
| `MB`  | Mean bias                     | none           | `-abs(x)`     |

You can [add your own](configuration.md#custom-metrics).

## From raw values to scores

Each leaf is scored on its own, in four steps:

1. **Check** the values against the bounds of the metric. Missing, infinite and non-numeric values are refused.
2. **Standardize** them with the transform, giving values `X` which are 0 or negative.
3. **Rescale** them: `Y = sigma * (X + delta)`.
    - `delta = tolerance_parameter * abs(max(X))` moves the values toward the ideal. It is 0 by default.
    - `sigma = 1 / abs(mean(X + delta))` centers the ensemble on -1.
4. **Apply the scoring profile** to `Y`, giving scores between 0 and 1. A value of 0 scores 1.

Because of step 3, scores are **relative**: an average value of the ensemble lands at -1, whatever the units of the metric. This is what makes scores of different metrics comparable and lets them be averaged.

By default the ensemble is the data being scored. With a `scale_ensemble`, `sigma` comes from that reference instead, so a value keeps the same score whatever it is scored with. A nonzero `tolerance_parameter` is the exception, since `delta` always comes from the scored data.

!!! note "Perfect ensembles"
    When every value of a leaf is perfect, there is no scale and nothing to rank. This raises a `ValidationError`, unless you pass `on_perfect="one"` to give them all a score of 1.

## Scoring profiles

The `profile` parameter picks the curve applied to the rescaled values `Y`.

### Linear

A straight line: 1 at `Y = 0`, 0.5 at `Y = -1`, and 0 at `Y = -2` and below.

### Cubic (default)

A cubic curve through the same three points. `cubic_steepness`, between 0 and 100, sets how steep it is at the extremes, near `Y = 0` and `Y = -2`: the higher the value, the more differences there weigh.

| `cubic_steepness` | Shape                                                           |
| ----------------- | --------------------------------------------------------------- |
| below 33.3        | Steepest at the center (`Y = -1`), flatter near 0 and -2.       |
| 33.3              | The straight line of the linear profile.                        |
| above 33.3        | Flattest at the center, steeper near 0 and -2.                  |

The default is 50.

### Exponential

The score is `beta ** Y`, which is never exactly 0. `beta` is not fixed: it is searched for each leaf within `exp_beta_bounds`, by successively finer steps (`exp_beta_increments`). By default the search keeps the `beta` which spreads the scores the most (largest standard deviation), so that candidates are well told apart. The search needs values with some spread, and raises a [`ConvergenceError`][scoringtree.ConvergenceError] when the best `beta` is on the edge of the range.

## Aggregation

A parent node's score is the weighted mean of its children's scores, using their `rweight`, candidate by candidate. This is repeated from the leaves up to the root. The data of the children must share the same index labels.

```python
for leaf, values in zip(tree.leaves, ([0.9, 0.5], [0.8, 0.6], [0.7, 0.9])):
    leaf.data = values
    leaf.data_type = "CC"

scores = st.compute_scores(tree)
a, b = scores.children
assert (scores.data - (0.75 * a.data + 0.25 * b.data)).abs().max() < 1e-12
```
