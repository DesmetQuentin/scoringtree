from typing import Optional, Any, Dict

from .config import ScoreConfig
from .metric import Metric

_config = ScoreConfig()


def configure(
    yaml_file: Optional[str] = None,
    config: Dict[str, Any] = {},
    metrics: Dict[str, Metric] = {},
) -> None:
    # Override with parameters provided in `yaml_file`
    if yaml_file is not None:
        _config.update_from_yaml(yaml_file, check_compatibility=False)
    # Override with parameters provided in argument + Check compatibility
    _config.update_from_dict(config=config, metrics=metrics)
    # Run configuration-dependent initializations
    _config.configure_scoring_profiles()
    _config.ready = True


from .score import (
    compute_leaf_scores,
    compute_scores,
)
