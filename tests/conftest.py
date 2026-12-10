import pytest

from creditrisk.data import generate
from creditrisk.train import save, train


@pytest.fixture(scope="session")
def frame():
    return generate(12_000, seed=11)


@pytest.fixture(scope="session")
def trained(frame):
    return train(frame, include_torch=False)


@pytest.fixture(scope="session")
def model_path(trained, tmp_path_factory):
    return save(trained, tmp_path_factory.mktemp("artifacts"))
