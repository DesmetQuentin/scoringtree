import numpy as np
import pytest

from scoringtree import configure_scoring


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
