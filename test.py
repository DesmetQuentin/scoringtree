import yaml
import scoringtree as stree
import logging

logging.basicConfig(
    level=logging.DEBUG,
    format="%(name)s(%(funcName)s) - [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler()],
)


## 1. Construct the aggregation tree
tree = stree.file_to_tree("aggregation_tree.sh", node_type=stree.WeightedNode)
# tree = stree.file_to_tree("full_aggregation_tree.sh", node_type=stree.WeightedNode)


## 1.bis Check
tree.hshow()
print("")


## 2. Assign weights
stree.set_weight_by_name(tree, dict(CC=1, NSD=2))
stree.mul_weight_by_name(tree, dict(CC=22 * 43.2, NSD=10 * 43.2))
stree.set_weight_by_name(tree, dict(DJF=3, JJA=1))
stree.mul_children_weight(tree.children[1], dict(DJF=2, JJA=1))

tree.compute_rweights()  # Compute relative weights


## 2.bis Check
tree.show()
print(stree.contrib_by_names(tree.children[0], ("CC", "NSD", "MB")))
print(stree.contrib_by_names(tree.children[1], ("CC", "NSD", "MB")))
print(stree.contrib_by_names(tree.children[2], ("CC", "NSD", "MB")))
print(stree.contrib_by_depth(tree, depth=3))
print("")


## 3. Loop over the leaves and:
##    - Set leaf.data with your evaluation metrics' results in a pandas.Series
##    - Set leaf.data_type with a metric str among those defined in metrics.yaml (add yours if needed)
for leaf in tree.leaves:
    if stree.match_path(leaf, "*CC"):
        if stree.match_path(leaf, "*DJF*"):
            sd = 0.3
        elif stree.match_path(leaf, "*JJA*"):
            sd = 0.5
        else:
            sd = 0.2
        leaf.data = stree.random_statistics("CC", sd=sd)
        leaf.data_type = "CC"
    elif stree.match_path(leaf, "*NSD"):
        if stree.match_path(leaf, "*DJF*"):
            sd = 0.3
        elif stree.match_path(leaf, "*JJA*"):
            sd = 0.5
        else:
            sd = 0.2
        leaf.data = stree.random_statistics("NSD", sd=sd)
        leaf.data_type = "NSD"
    elif stree.match_path(leaf, "*MB"):
        if stree.match_path(leaf, "*DJF*"):
            sd = 15
        elif stree.match_path(leaf, "*JJA*"):
            sd = 10
        else:
            sd = 3
        leaf.data = stree.random_statistics("MB", sd=sd)
        leaf.data_type = "MB"


## 4. Configure and compute the scores
# stree.configure_scoring("config_metrics.yaml")
stree.configure_scoring()

tree_scores = stree.compute_scores(tree)


## 4.bis Check
tree_scores.show()
print("")

print(tree_scores.data)
