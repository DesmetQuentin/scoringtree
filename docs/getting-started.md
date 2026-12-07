# Getting started

This page goes through the four steps of an evaluation: build a tree, weight it, fill its leaves, compute the scores. The code blocks follow each other and can be pasted into one script.

## 1. Build the aggregation tree

The tree says how your results are grouped. [`bash_to_tree`][scoringtree.bash_to_tree] describes it with the brace expansion of the shell:

```python
import numpy as np
import pandas as pd

import scoringtree as st

tree = st.bash_to_tree(
    "Total/{Variability/{Region1,Region2}/{CC,NSD},Mean/{DJF,JJA}/MB}"
)
tree.show()
```

```text
Total
├── Variability
│   ├── Region1
│   │   ├── CC
│   │   └── NSD
│   └── Region2
│       ├── CC
│       └── NSD
└── Mean
    ├── DJF
    │   └── MB
    └── JJA
        └── MB
```

## 2. Assign weights

A weight says how much a node counts among its siblings. Siblings are either all weighted or all unweighted, in which case they count equally.

```python
st.set_children_weights(tree, dict(Variability=2, Mean=1))  # below one node
st.set_weight_by_name(tree, dict(CC=1, NSD=2))  # every node with these names
st.set_weight_by_name(tree, dict(DJF=3, JJA=1))
tree.show()
```

Check what the weights amount to before scoring anything:

```python
print(st.contrib_by_child(tree))  # share of each child of the root
print(st.contrib_by_names(tree, ("CC", "NSD", "MB")))  # share of each metric
```

## 3. Fill the leaves

Each leaf needs two things:

- `data`: its evaluation results, one value per candidate (model, experiment, run...). All leaves hold the same number of values.
- `data_type`: the name of the [metric](concepts.md#metrics) which scores them.

Here the results are random, and the leaf names are metric names:

```python
rng = np.random.default_rng(0)
fake_results = {
    "CC": lambda: rng.uniform(0.5, 1.0, 30),
    "NSD": lambda: rng.uniform(0.7, 1.3, 30),
    "MB": lambda: rng.normal(0.0, 5.0, 30),
}
for leaf in tree.leaves:
    leaf.data = pd.Series(fake_results[leaf.name]())  # replace with your own
    leaf.data_type = leaf.name
```

## 4. Compute the scores

[`compute_scores`][scoringtree.compute_scores] returns a copy of the tree where every node holds one score per candidate. The tree you passed is not modified.

```python
scores = st.compute_scores(tree)
scores.show()
print(scores.data)  # one overall score per candidate
print(scores.children[0].data)  # the same for 'Variability' only
```

To get the scores of all nodes as a table, one column per node:

```python
table = st.data_to_dataframe(scores)
print(table["/Total/Mean/DJF"])
```

## Other ways to build a tree

### From a file

[`file_to_tree`][scoringtree.file_to_tree] reads the same brace syntax from a file, where it can be spread over several lines and commented. Names containing spaces are quoted.

```python
from pathlib import Path

Path("tree.sh").write_text(
    """
    Final/{
        "Temporal variability"/{Region1,Region2}/{CC,NSD},  # a comment
        "Mean value"/{DJF,JJA}/MB
    }
    """,
    encoding="utf-8",
)
st.file_to_tree("tree.sh").show()
```

### From a directory

[`dir_to_tree`][scoringtree.dir_to_tree] mirrors the layout of the subdirectories:

```python
Path("results/temperature/europe").mkdir(parents=True)
st.dir_to_tree("results").show()
```

### From paths, with attributes

[`dict_to_tree`][scoringtree.dict_to_tree] takes the attributes of each node, weights included:

```python
weighted = st.dict_to_tree(
    {
        "Total/CC": {"weight": 1, "data_type": "CC"},
        "Total/NSD": {"weight": 2, "data_type": "NSD"},
    }
)
weighted.show()
```

Trees can also be built from lists, nested dictionaries, pandas or Polars DataFrames, tree strings and Newick strings: see [Tree construction](api/construction.md).

## Loading results from a DataFrame

When the results are already in a table whose columns are the paths of the leaves, [`dataframe_to_data`][scoringtree.dataframe_to_data] fills them all at once:

```python
small = st.bash_to_tree("Total/{CC,NSD}")
results = pd.DataFrame(
    {"Total/CC": [0.9, 0.7, 0.8], "Total/NSD": [1.1, 0.8, 1.3]},
    index=["model A", "model B", "model C"],
)
st.dataframe_to_data(small, results, data_type=lambda path: path.split("/")[-1])
print(st.compute_scores(small).data)
```

The index of the data is kept, so the scores are labeled by candidate.

## Scoring against a reference ensemble

Scores are relative: by default, the scale of each leaf comes from the values being scored. To keep a fixed scale, for instance to score one new candidate against a reference set, pass a second tree holding the reference data at the same paths:

```python
new = st.bash_to_tree("Total/{CC,NSD}")
st.dataframe_to_data(
    new,
    pd.DataFrame({"Total/CC": [0.85], "Total/NSD": [1.05]}, index=["model D"]),
    data_type=lambda path: path.split("/")[-1],
)
print(st.compute_scores(new, scale_ensemble=small).data)
```

A longer script is in [`example/example.py`](https://github.com/DesmetQuentin/scoringtree/blob/master/example/example.py).
