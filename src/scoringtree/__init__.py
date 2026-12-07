from importlib.metadata import version

from .errors import ConvergenceError, ScoringTreeError, ValidationError
from .score import (
    Metric,
    ScoringConfig,
    compute_leaf_scores,
    compute_scores,
    get_default_config,
)
from .score import configure as configure_scoring
from .tree import (
    WeightedNode,
    bash_to_tree,
    contrib_by_child,
    contrib_by_depth,
    contrib_by_name,
    contrib_by_names,
    data_to_dataframe,
    dataframe_to_data,
    dataframe_to_tree,
    dataframe_to_tree_by_relation,
    dict_to_tree,
    dir_to_tree,
    file_to_tree,
    find_leaves,
    find_leaves_match_path,
    list_to_tree,
    list_to_tree_by_relation,
    match_path,
    mul_children_weights,
    mul_weight_by_name,
    nested_dict_to_tree,
    newick_to_tree,
    polars_to_tree,
    polars_to_tree_by_relation,
    print_tree,
    set_children_weights,
    set_weight_by_name,
    str_to_tree,
)
from .utils import alongdepth_iter

__version__ = version("scoringtree")
