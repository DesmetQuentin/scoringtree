import numpy as np
import pytest

from scoringtree.score import _config


@pytest.fixture(autouse=True)
def fresh_scoring_config():
    """Isolates tests from each other: the scoring configuration is global."""
    _config.reset()
    yield
    _config.reset()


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
