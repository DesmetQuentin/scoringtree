import os
import tempfile

import yaml

from scoringtree.score import configure


class TestConfigure:
    def test(self):
        with tempfile.TemporaryDirectory() as d:
            fn = os.path.join(d, "config.yaml")
            config_dict = {
                "config": {},
                "metrics": dict(RMSE={}),
            }
            with open(fn, "w") as f:
                yaml.dump(config_dict, f)
            configure(yaml_file=fn, reset=True)
