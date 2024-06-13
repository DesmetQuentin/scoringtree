__version__ = "1.0"
from .tree import (
    WeightedNode,
    contrib_by_depth,
    contrib_by_children,
    contrib_by_name,
    contrib_by_names,
    dir_to_tree,
    list_to_tree,
    file_to_tree,
    set_weight_by_name,
    mul_weight_by_name,
    set_children_weight,
    mul_children_weight,
    find_leaves,
    match_path,
    find_leaves_match_path,
)
from .score import (
    configure as configure_scoring,
    compute_leaf_scores,
    compute_scores,
)
from .utils import (
    random_statistics,
)
