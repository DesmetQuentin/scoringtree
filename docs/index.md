# scoringtree

Score computation with tree-structured data for Python.

Evaluating a model or a system often produces many metrics, over many variables, regions or periods. scoringtree organizes them in a weighted tree, turns the results on each leaf into scores between 0 and 1 (1 is best), and aggregates them up to the root. You get one score per node, from the finest detail to the overall result.

## Installation

=== "pip"

    ```bash
    pip install scoringtree
    ```

=== "uv"

    ```bash
    uv add scoringtree
    ```

To build trees from [Polars](https://pola.rs/) DataFrames, install the `polars` extra, as in `pip install "scoringtree[polars]"`.

scoringtree requires Python 3.11 or later.

## Where to go next

- [Getting started](getting-started.md): from an empty script to the scores of a tree.
- [Concepts](concepts.md): trees, weights, metrics and scoring profiles.
- [Configuration](configuration.md): every parameter, YAML files and custom metrics.
- [Errors](errors.md): what scoringtree raises, and why.
- [API reference](api/scoring.md): every public function and class.

## Acknowledgments

scoringtree is built on [bigtree](https://github.com/kayjan/bigtree) by Kay Jan. Its trees are bigtree trees: [`WeightedNode`][scoringtree.WeightedNode] extends bigtree's `Node`, and most tree constructors wrap bigtree's own. For everything about navigating, searching and modifying trees, see the [bigtree documentation](https://bigtree.readthedocs.io).
