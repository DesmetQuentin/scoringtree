# Errors

The errors scoringtree raises on purpose derive from [`ScoringTreeError`][scoringtree.ScoringTreeError]:

| Exception                                           | Also a         | Raised when                                                      |
| --------------------------------------------------- | -------------- | ---------------------------------------------------------------- |
| [`ValidationError`][scoringtree.ValidationError]    | `ValueError`   | An input is invalid: data, weights, configuration, tree.         |
| [`ConvergenceError`][scoringtree.ConvergenceError]  | `RuntimeError` | The `beta` search of the exponential profile does not converge.  |

Wrong argument types raise a plain `TypeError`. Errors of the underlying libraries, such as bigtree's when a tree cannot be built, are not wrapped.

## ValidationError

The message names the node and the value at fault. Common causes:

- a leaf without `data` or `data_type`, or a `data_type` which names no metric;
- leaves holding different numbers of values;
- NaN or infinite values, or values outside the bounds of the metric;
- siblings mixing weighted and unweighted nodes;
- a [perfect ensemble](concepts.md#from-raw-values-to-scores), which needs `on_perfect="one"`.

```python
import scoringtree as st

tree = st.bash_to_tree("Total/{CC,NSD}")
try:
    st.compute_scores(tree)
except st.ValidationError as error:
    print(error)  # Missing data for /Total/CC. Can't compute leaf scores.
```

## ConvergenceError

The exponential profile searches `beta` within `exp_beta_bounds`. When the best value is on the edge of that range, a better one may lie outside, so scoringtree raises instead of returning scores you did not ask for.

The exception keeps those scores in its `scores` attribute. They belong to the leaf which failed.

```python
config = st.ScoringConfig(
    parameters={
        "profile": "exponential",
        "exp_beta_bounds": (1, 2),
        "exp_beta_increments": (0.1,),
    }
)
try:
    st.compute_leaf_scores([0.99, 0.9, 0.2], config.metrics["CC"], config=config)
except st.ConvergenceError as error:
    print(error)
    print(error.scores)  # obtained on the edge of the range
```

What to try:

- widen `exp_beta_bounds`;
- reduce `tolerance_parameter`, if you set one;
- tune `beta` on a larger reference with `scale_ensemble`, when the data is a small ensemble;
- use the `cubic` or `linear` [profile](concepts.md#scoring-profiles), which need no search.
