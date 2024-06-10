import yaml
import mytree
import logging

logging.basicConfig(
    level=logging.DEBUG,
    format="%(name)s(%(funcName)s) - [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler()],
)


## 1. Construct the aggregation tree
# tree = mytree.dir_to_tree('tree')
tree = mytree.file_to_tree("aggregation_tree.sh", node_type=mytree.WeightedNode)
# tree = mytree.file_to_tree("full_aggregation_tree.sh", node_type=mytree.WeightedNode)


## 1.bis Check
tree.hshow()


## 2. Assign weights
mytree.set_weight_by_name(tree, dict(CC=1, NSD=2))
mytree.mul_weight_by_name(tree, dict(CC=22 * 43.2, NSD=10 * 43.2))
mytree.set_weight_by_name(tree, dict(DJF=3, JJA=1))
mytree.mul_children_weight(tree.children[1], dict(DJF=2, JJA=1))

tree.compute_rweights()  # Compute relative weights


## 2.bis Check
tree.show()
print(mytree.contrib_by_names(tree.children[0], ("CC", "NSD", "MB")))
print(mytree.contrib_by_names(tree.children[1], ("CC", "NSD", "MB")))
print(mytree.contrib_by_names(tree.children[2], ("CC", "NSD", "MB")))
print(mytree.contrib_by_depth(tree, depth=3))
print(tree)


## 3. Loop over the leaves and:
##    - Set leaf.data with your evaluation metrics' results in a pandas.Series
##    - Set leaf.data_type with a metric str among those defined in metrics.yaml (add yours if needed)
for leaf in tree.leaves:
    if mytree.match_path(leaf, "*CC"):
        if mytree.match_path(leaf, "*DJF*"):
            sd = 0.3
        elif mytree.match_path(leaf, "*JJA*"):
            sd = 0.5
        else:
            sd = 0.2
        leaf.data = mytree.random_statistics("CC", sd=sd)
        leaf.data_type = "CC"
    elif mytree.match_path(leaf, "*NSD"):
        if mytree.match_path(leaf, "*DJF*"):
            sd = 0.3
        elif mytree.match_path(leaf, "*JJA*"):
            sd = 0.5
        else:
            sd = 0.2
        leaf.data = mytree.random_statistics("NSD", sd=sd)
        leaf.data_type = "NSD"
    elif mytree.match_path(leaf, "*MB"):
        if mytree.match_path(leaf, "*DJF*"):
            sd = 15
        elif mytree.match_path(leaf, "*JJA*"):
            sd = 10
        else:
            sd = 3
        leaf.data = mytree.random_statistics("MB", sd=sd)
        leaf.data_type = "MB"

with open("metrics.yaml", "r") as file:
    config = yaml.safe_load(file)

X = eval(f"lambda x: {config['MB']['X']}")

print(X(1))
print(X(-1))


tree_scores = mytree.compute_scores(tree)
tree_scores.show()
print(tree_scores.data)
"""
tree_ranks = mytree.score_to_rank(tree_scores)
tree_score_rank = mytree.stat_to_score_rank(tree)
"""
