import logging
import sys

sys.path.append("../")

import scoringtree as st

logging.basicConfig(
    level=logging.INFO,
    format="%(name)s(%(funcName)s) - [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler()],
)


""" 1. Constructs the aggregation tree """
tree = st.file_to_tree("aggregation_tree.sh", node_type=st.WeightedNode)


""" 1.bis Check """
tree.hshow()
print("")


""" 2. Assigns weights """
st.set_weight_by_name(tree, dict(CC=1, NSD=2))
st.mul_weight_by_name(tree, dict(CC=22 * 43.2, NSD=10 * 43.2))
st.set_weight_by_name(tree, dict(DJF=3, JJA=1))
st.mul_children_weight(tree.children[1], dict(DJF=2, JJA=1))


""" 2.bis Computes relative weights
Relative weights will be computed anyways in the scoring procedure if they do
not exist yet. However it is more efficient to do it explicitely here, as soon
as one have set one's weights.
"""
tree.compute_rweights()


""" 2.ter Check """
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
  - Set leaf.data_type with a metric str among those defined in metrics.yaml (add yours if needed)
"""
for leaf in tree.leaves:
    if st.match_path(leaf, "*CC"):
        # Replace with one's own calculations
        if st.match_path(leaf, "*DJF*"):
            sd = 0.3
        elif st.match_path(leaf, "*JJA*"):
            sd = 0.5
        else:
            sd = 0.2
        leaf.data = st.random_statistics("CC", sd=sd)
        leaf.data_type = "CC"
    elif st.match_path(leaf, "*NSD"):
        if st.match_path(leaf, "*DJF*"):
            sd = 0.3
        elif st.match_path(leaf, "*JJA*"):
            sd = 0.5
        else:
            sd = 0.2
        leaf.data = st.random_statistics("NSD", sd=sd)
        leaf.data_type = "NSD"
    elif st.match_path(leaf, "*MB"):
        if st.match_path(leaf, "*DJF*"):
            sd = 15
        elif st.match_path(leaf, "*JJA*"):
            sd = 10
        else:
            sd = 3
        leaf.data = st.random_statistics("MB", sd=sd)
        leaf.data_type = "MB"


"""4. Configures and computes the scores"""
st.configure_scoring()
# st.configure_scoring("config_metrics.yaml")

tree_scores = st.compute_scores(tree)


"""4.bis Check"""
tree_scores.show()
print("")

print(tree_scores.data)
