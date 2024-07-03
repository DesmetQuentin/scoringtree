from typing import Optional, Any, Dict

from .config import ScoreConfig
from .metric import Metric

_config = ScoreConfig()


def configure(
    yaml_file: Optional[str] = None,
    config: Dict[str, Any] = {},
    metrics: Dict[str, Metric] = {},
) -> None:
    """Configures the scoring system for the application.

    This function sets up the scoring configuration by loading parameters from
    a YAML file (if provided), updating the configuration with additional
    parameters, and then configuring the appropriate scoring profiles.

    Args:
        yaml_file (str, optional):
            Path to a YAML file containing configuration parameters.
        config (Dict[str, Any], optional):
            Additional configuration parameters to override the YAML settings.
        metrics (Dict[str, Metric], optional):
            Custom metrics to be added or updated.

    Raises:
        ValueError: If there are issues with the configuration parameters or
                    compatibility between them.
    """
    # Override with parameters provided in `yaml_file`
    if yaml_file is not None:
        _config.update_from_yaml(yaml_file, check_compatibility=False)
    # Override with parameters provided in argument + Check compatibility
    _config.update_from_dict(config=config, metrics=metrics)
    # Run configuration-dependent initializations
    _config.configure_scoring_profiles()
    _config.set_ready()


from .score import (
    compute_leaf_scores,
    compute_scores,
)
