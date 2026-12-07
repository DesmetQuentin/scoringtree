import logging
from pathlib import Path

import numpy as np
import pandas as pd

import scoringtree as st

logging.basicConfig(
    level=logging.INFO,
    format="%(name)s(%(funcName)s) - [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler()],
)


""" 1. Constructs the aggregation tree """
tree = st.file_to_tree(Path(__file__).parent / "aggregation_tree.sh")


""" 1.bis Check """
tree.hshow()
print("")


""" 2. Assigns weights """
st.set_weight_by_name(tree, dict(CC=1, NSD=2))
st.mul_weight_by_name(tree, dict(CC=22 * 43.2, NSD=10 * 43.2))
st.set_weight_by_name(tree, dict(DJF=3, JJA=1))
st.mul_children_weights(tree.children[1], dict(DJF=2, JJA=1))


""" 2.bis Check """
tree.show()
print(
    f"Under {tree.children[0].name}: ",
    st.contrib_by_names(tree.children[0], ("CC", "NSD", "MB")),
)
print(
    f"Under {tree.children[1].name}: ",
    st.contrib_by_names(tree.children[1], ("CC", "NSD", "MB")),
)
print(
    f"Under {tree.children[2].name}: ",
    st.contrib_by_names(tree.children[2], ("CC", "NSD", "MB")),
)
print("At depth 3:", st.contrib_by_depth(tree, depth=3))
print("")


""" 3. Loops over the leaves and:
  - Set leaf.data with your evaluation metrics' results in a pandas Series
  - Set leaf.data_type with a metric str among those defined in config_metrics.yaml
    (add yours if needed)
"""
rng = np.random.default_rng(0)
# Spread of the fake statistics, per season (or other) and per metric
SPREAD = {"CC": (0.3, 0.5, 0.2), "NSD": (0.3, 0.5, 0.2), "MB": (15, 10, 3)}


def fake_statistics(metric: str, sd: float, size: int = 30) -> pd.Series:
    """Random values standing for evaluation results: replace with your own."""
    noise = rng.normal(0, sd, size)
    if metric == "CC":
        return pd.Series(np.clip(1 - np.abs(noise), -1, 1))
    if metric == "NSD":
        return pd.Series(np.abs(1 + noise))
    return pd.Series(noise)


for leaf in tree.leaves:
    djf, jja, other = SPREAD[leaf.name]
    if st.match_path(leaf, "*DJF*"):
        sd = djf
    elif st.match_path(leaf, "*JJA*"):
        sd = jja
    else:
        sd = other
    leaf.data = fake_statistics(leaf.name, sd)
    leaf.data_type = leaf.name


"""4. Configures and computes the scores"""
st.configure_scoring()
# st.configure_scoring(Path(__file__).parent / "config_metrics.yaml")

tree_scores = st.compute_scores(tree)


"""4.bis Check"""
tree_scores.show()
print("")

print(tree_scores.data)
