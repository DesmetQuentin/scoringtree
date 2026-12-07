import os

import numpy as np
import pytest
from hypothesis import HealthCheck, settings

from scoringtree import configure_scoring

settings.register_profile(
    "dev",
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)
# The same examples at every run, so that CI cannot fail by chance
settings.register_profile(
    "ci",
    settings.get_profile("dev"),
    derandomize=True,
    database=None,
    print_blob=True,
)
settings.load_profile(os.environ.get("HYPOTHESIS_PROFILE", "dev"))


@pytest.fixture(autouse=True)
def fresh_scoring_config():
    """Isolates tests from each other: the scoring configuration is global."""
    configure_scoring(reset=True)
    yield
    configure_scoring(reset=True)


@pytest.fixture
def rng():
    """Seeded random generator, so that failures are reproducible."""
    return np.random.default_rng(1234)


@pytest.fixture
def capture(capsys):
    """Returns what a function prints to the standard output."""

    def _capture(func, *args, **kwargs):
        func(*args, **kwargs)
        return capsys.readouterr().out.strip()

    return _capture
