import re
import subprocess
import sys
from pathlib import Path

EXAMPLE = Path(__file__).parents[1] / "example" / "example.py"


def test_example_runs(tmp_path):
    result = subprocess.run(
        [sys.executable, str(EXAMPLE)],
        cwd=tmp_path,
        capture_output=True,
        encoding="utf-8",
    )
    assert result.returncode == 0, result.stderr


def test_example_configuration_file_is_found_from_any_directory():
    match = re.search(r"# st\.configure_scoring\((.*)\)", EXAMPLE.read_text())
    assert match and "__file__" in match.group(1)
    assert (EXAMPLE.parent / "config_metrics.yaml").exists()
