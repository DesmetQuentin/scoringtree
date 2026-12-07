# Changelog

All notable changes to scoringtree are documented here. The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

From 2.0.0, the project follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html). The versions before it were never published, and their breaking changes did not bump the major number.

## Unreleased

## 2.0.0 - 2026-12-07

First public release.

## 1.10.5 - 2026-12-07

### Added

- This changelog, also available on the documentation site.

## 1.10.4 - 2026-12-07

### Added

- Documentation site: guide pages and API reference.
- The license notice of bigtree is shipped with the package.

## 1.10.3 - 2026-12-07

### Added

- README, also used as the project description on PyPI.

## 1.10.2 - 2026-12-07

### Changed

- Complete package metadata. The source distribution now includes the tests and the example.

## 1.10.1 - 2026-12-07

### Changed

- Internal cleanup and a test suite with full line and branch coverage. No change for users.

## 1.10.0 - 2026-12-07

### Added

- Support for Python 3.14.

### Removed

- **Breaking:** support for Python 3.10. Python 3.11 or later is required.

## 1.9.0 - 2026-12-07

### Changed

- **Breaking:** bigtree 1.5.3 or later, below 2, is required.
- The `polars` extra requires polars 1.28 or later.
- pandas 3 is allowed.

### Fixed

- `WeightedNode.describe` and `WeightedNode.set_attrs` accept the same arguments as in bigtree.

## 1.8.0 - 2026-12-07

### Added

- `ScoringTreeError`, the base class of the errors raised on purpose, and `ValidationError`, which is also a `ValueError`.
- `ScoringConfig.replace` and `get_default_config`.
- `compute_leaf_scores` accepts any ordered one-dimensional collection, not only a Series.
- Configurations with string expressions can be pickled and compared.
- Type hints: constructors are typed as returning a `WeightedNode` when `node_type` is omitted, and paths accept `os.PathLike`.

### Changed

Scoring:

- **Breaking:** `raise_error` is replaced by `on_perfect`, which takes `"raise"` (default) or `"one"`.
- **Breaking:** the first argument of `compute_leaf_scores` is named `data` and that of `compute_scores` is named `tree`. All their optional arguments are keyword-only.
- **Breaking:** with a `scale_ensemble`, the tolerance now comes from the scored data, so that no score exceeds 1, and the exponential profile tunes its beta on the scaling ensemble. Scores can differ from earlier versions.
- **Breaking:** empty, NaN and infinite data are refused, as is tuning the exponential beta on data without spread.
- **Breaking:** the leaves of a tree must hold data of the same length.

Configuration:

- **Breaking:** `ScoringConfig` is immutable. Its `config` attribute is renamed `parameters`, and its `update` and `reset` methods are replaced by `replace`.
- **Breaking:** the `config` argument of `ScoringConfig` and `configure_scoring` is renamed `parameters`, and arguments other than `yaml_file` are keyword-only.
- **Breaking:** `Metric` is immutable, checked when created, and requires a name.
- **Breaking:** NaN, infinite and mistyped parameters are refused.

Trees:

- **Breaking:** the optional arguments of the tree constructors, `print_tree`, `find_leaves`, `contrib_by_depth`, `alongdepth_iter`, `dataframe_to_data` and `data_to_dataframe` are keyword-only.
- **Breaking:** `dataframe_to_data` takes the tree first: `dataframe_to_data(tree, df)`. The `root` argument of `data_to_dataframe` is named `tree`, and its traversal options are spelled out instead of `**kwargs`.
- **Breaking:** `WeightedNode` requires a name, and every argument after it is keyword-only.
- **Breaking:** node data is stored as a one-dimensional Series, copied from the input.
- **Breaking:** `WeightedNode.empty_data` is renamed `clear_data`.
- **Breaking:** weights must be finite real numbers. The weight helpers refuse unknown names and missing children, and modify nothing when they raise.
- **Breaking:** the dictionary argument of `mul_weight_by_name` and `mul_children_weights` is named `factors`.
- **Breaking:** aggregation refuses children whose data do not share the same index.
- **Breaking:** `contrib_by_names` returns 0.0 instead of `None` for an absent name, and refuses a single string.
- **Breaking:** on a subtree, the `contrib_*` functions use the real path names of the nodes as keys.

### Removed

- **Breaking:** the functions of bigtree are no longer re-exported. Import them from `bigtree`.
- **Breaking:** `compile_expression` is internal.
- **Breaking:** `ConvergenceError` moved to `scoringtree.errors`. It is still exported by `scoringtree`.
- **Breaking:** `scoringtree.score.configure` is renamed `configure_scoring`.

### Fixed

- Paths are matched case-sensitively on every platform.
- Scoring a subtree returns a detached tree, and the scaling ensemble is matched to it by position.
- Names containing the path separator no longer break scoring.
- Weights are kept by bigtree's functions (copying, exporting), and data is kept when bigtree's helpers build trees.
- Relative weights are updated after `del node.children`.
- A refused node is not left attached to its parent.
- Aggregation keeps the order of the first child's index, keeps huge weights finite and clips scores to [0, 1].
- Small nonzero weights are no longer displayed as 0.
- `dir_to_tree` names the root after the directory whatever the form of the path.
- `dataframe_to_data` matches columns to whole node paths, and `data_to_dataframe` returns an empty DataFrame when no node has data.
- Clearer errors for malformed YAML files, invalid metrics, failing transforms and wrong argument types.
- The exponential beta search never tries values above its upper bound, and refuses increments too large for it.

## 1.7.0 - 2026-12-04

### Added

- `ScoringConfig`, and a `config` argument to `compute_scores` and `compute_leaf_scores`.
- `ConvergenceError`, a `RuntimeError` which keeps the scores obtained.

### Changed

- **Breaking:** strings in a configuration are limited to a safe subset of lambdas and NumPy functions. Arbitrary code is no longer run.
- **Breaking:** `compute_leaf_scores` returns the scores only, instead of a pair with an exit flag, and raises `ConvergenceError`.
- **Breaking:** unknown parameters and YAML sections are refused.

### Fixed

- An invalid configuration update changes nothing.
- A `data_type` naming no metric gives a clear `ValueError`.

## 1.6.0 - 2026-12-04

### Added

- `print_tree` is exported by `scoringtree`.
- Type information is shipped with the package (`py.typed`).

### Changed

- **Breaking:** the `reference` argument of `compute_scores` and `compute_leaf_scores` is renamed `scale_ensemble`.
- **Breaking:** a perfect ensemble (all values ideal) is refused, unless `raise_error=False` gives every value a score of 1.
- **Breaking:** polars is optional: install `scoringtree[polars]`.
- Python 3.10 or later is required.
- Dependencies are version ranges instead of exact pins.

### Removed

- **Breaking:** `set_children_weight` and `mul_children_weight`. Use `set_children_weights` and `mul_children_weights`.

### Fixed

- Bounds and weights equal to 0 are no longer ignored by the checks.
- The exponential profile reports non-convergence on both edges of the beta range, and handles ties.
- Aggregating children without data raises instead of failing obscurely.
- `dir_to_tree` works on Windows.

## 1.5.0 - 2026-10-23

### Added

- A `reference` argument to `compute_scores` and `compute_leaf_scores`, to score data on the scale of a reference ensemble.

## 1.4.1 - 2025-01-21

### Added

- `set_children_weights` and `mul_children_weights`.

### Deprecated

- `set_children_weight` and `mul_children_weight`.

## 1.4.0 - 2025-01-20

### Added

- `dataframe_to_data` and `data_to_dataframe`.

## 1.3.11 - 2025-01-20

### Fixed

- Type hint of the `children` setter of `WeightedNode`.

## 1.3.10 - 2024-09-04

### Fixed

- The package could not be imported in 1.3.9.

## 1.3.9 - 2024-09-04

### Removed

- The `utils.testing` module and its `random_statistics` function.

## 1.3.8 - 2024-09-04

### Fixed

- Relative weights are updated when children are moved from another node.

## 1.3.7 - 2024-09-04

### Fixed

- Aggregating scores of the same type no longer warns about different types.

## 1.3.6 - 2024-09-04

### Fixed

- Aggregating a node without children leaves its data unchanged.

## 1.3.5 - 2024-09-04

### Changed

- The string representation of a node names the type of its data.

## 1.3.4 - 2024-09-04

### Fixed

- `WeightedNode` refuses negative weights when created.

## 1.3.3 - 2024-09-04

### Added

- `WeightedNode.copy`, which computes the relative weights before copying.

### Removed

- `WeightedNode.compute_rweights`: relative weights are computed when needed.

## 1.3.2 - 2024-09-04

### Changed

- `WeightedNode.compound_weight` is renamed `compound_rweight`.

## 1.3.1 - 2024-09-04

### Fixed

- A NumPy deprecation warning in the exponential profile.

## 1.3.0 - 2024-09-04

### Changed

- The `reset` argument of `configure_scoring` defaults to `False`.

### Fixed

- Since 1.2.0, `configure_scoring` had no effect, or failed with `reset=False`.

## 1.2.2 - 2024-09-04

### Fixed

- `Metric` is exported by `scoringtree`.

## 1.2.1 - 2024-09-04

### Changed

- A transform or tuning function of the wrong type raises `TypeError` instead of `ValueError`.

## 1.2.0 - 2024-09-03

### Added

- A `reset` argument to `configure_scoring`, to start again from the defaults.

## 1.1.2 - 2024-09-02

### Changed

- `contrib_by_children` is renamed `contrib_by_child`.

## 1.1.1 - 2024-08-29

### Added

- `encoding` and `quote_ph` arguments to `file_to_tree`.

### Fixed

- Removal of comments by `file_to_tree`, including next to quoted names.

## 1.1.0 - 2024-08-24

### Changed

- Packaging no longer uses Poetry.

## 0.1.0 - 2024-08-19

### Added

- Weighted trees (`WeightedNode`), built with wrappers of bigtree's constructors, bash brace expansion, files and directories.
- Metrics and scoring of whole trees with the linear, cubic and exponential profiles.
- Helpers to set weights, analyze contributions and find leaves.
