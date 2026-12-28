import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def white_noise_series():
    rng = np.random.default_rng(42)
    index = pd.date_range("2000-01-01", periods=120, freq="MS")
    return pd.Series(rng.normal(size=120), index=index, name="white_noise")


@pytest.fixture
def random_walk():
    rng = np.random.default_rng(42)
    index = pd.date_range("2000-01-01", periods=120, freq="MS")
    return pd.Series(rng.normal(size=120).cumsum(), index=index, name="random_walk")


@pytest.fixture
def ar1_series():
    rng = np.random.default_rng(42)
    noise = rng.normal(size=120)
    values = np.zeros(120)
    for position in range(1, len(values)):
        values[position] = 0.7 * values[position - 1] + noise[position]
    index = pd.date_range("2000-01-01", periods=120, freq="MS")
    return pd.Series(values, index=index, name="ar1")


@pytest.fixture
def sample_series():
    index = pd.date_range("2020-01-01", periods=24, freq="MS")
    return pd.Series(np.arange(24, dtype=float), index=index, name="sample")
