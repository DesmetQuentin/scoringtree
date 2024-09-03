from typing import Any, Dict, Optional

from .config import _ScoreConfig
from .metric import Metric

_config = _ScoreConfig()


def configure(
    yaml_file: Optional[str] = None,
    config: Dict[str, Any] = {},
    metrics: Dict[str, Metric] = {},
    reset: bool = True,
) -> None:
    """Configures the scoring system.

    This function sets up the scoring configuration by loading parameters from
    a YAML file (if provided), updating the configuration with additional
    parameters, and then configuring the appropriate scoring profiles.

    Args:
        yaml_file (str, optional): Path to a YAML file containing configuration parameters.
        config (Dict[str, Any], optional): Additional configuration parameters to override the YAML settings.
        metrics (Dict[str, Metric], optional): Custom metrics to be added or updated.
        reset(bool, optional): Boolean for cancelling previous configurations and start over from the defaults.
            Defaults to True.

    Raises:
        ValueError: If there are issues with the configuration parameters or compatibility between them.
    """
    if reset:
        _config = _ScoreConfig()
    # Overrides with parameters provided in 'yaml_file'
    if yaml_file is not None:
        _config.update_from_yaml(yaml_file, check_compatibility=False)
    # Overrides with parameters provided in argument + Checks compatibility
    _config.update_from_dict(config=config, metrics=metrics)
    # Runs configuration-dependent initializations
    _config.configure_scoring_profiles()
    _config.set_ready()


from .score import compute_leaf_scores, compute_scores
