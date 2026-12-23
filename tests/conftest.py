import numpy as np
import pytest

from data.dataset import MOCK_DIR, load_dataset
from engine.pipeline import Engine, Settings
from engine.rules import Rules
from state.team import parse_state


@pytest.fixture(scope="session")
def dataset():
    return load_dataset(MOCK_DIR)


@pytest.fixture(scope="session")
def engine(dataset):
    return Engine(dataset, Rules())


@pytest.fixture(scope="session")
def demo_team():
    return parse_state((MOCK_DIR / "team.json").read_text())


@pytest.fixture(scope="session")
def settings():
    return Settings(n_sims=600, horizon=2, max_transfers=4)


@pytest.fixture(scope="session")
def outlook(engine, demo_team, settings):
    """The next four rounds of the synthetic season."""
    return engine.outlook(demo_team.round, engine.simulate(demo_team.round, settings=settings, weeks=4), settings)


@pytest.fixture
def rng():
    return np.random.default_rng(5)
