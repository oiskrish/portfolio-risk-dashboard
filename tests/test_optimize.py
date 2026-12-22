import numpy as np
import pandas as pd
import pytest

from src.optimize import (portfolio_volatility, sharpe_ratio, 
                          min_variance_portfolio, max_sharpe_portfolio,
                          efficient_frontier)


@pytest.fixture
def cov():
    # A: volatility 20%, B: volatility 10%, no correlation
    return pd.DataFrame([[0.04, 0.0], [0.0, 0.01]],
                        index=["A", "B"], columns=["A", "B"])


def test_min_variance_two_stocks(cov):
    w = min_variance_portfolio(cov)
    assert w["A"] == pytest.approx(0.2, abs=1e-4)
    assert w["B"] == pytest.approx(0.8, abs=1e-4)
    assert portfolio_volatility(w, cov) == pytest.approx(np.sqrt(0.008), abs=1e-4)


def test_weights_add_to_one(cov):
    assert min_variance_portfolio(cov).sum() == pytest.approx(1.0)


def test_max_sharpe_two_stocks(cov):
    mu = pd.Series([0.12, 0.06], index=["A", "B"])
    w = max_sharpe_portfolio(mu, cov, risk_free_rate=0.04)
    assert w["A"] == pytest.approx(0.5, abs=1e-3)
    assert w["B"] == pytest.approx(0.5, abs=1e-3)
    assert sharpe_ratio(w, mu, cov, 0.04) == pytest.approx(0.05 / np.sqrt(0.0125), abs=1e-4)


def test_efficient_frontier_ends(cov):
    mu = pd.Series([0.12, 0.06], index=["A","B"])
    frontier = efficient_frontier(mu, cov, n_points=10)
    first, last = frontier.iloc[0], frontier.iloc[-1]
    assert first["volatility"] == pytest.approx(np.sqrt(0.008))
    assert last["volatility"] == pytest.approx(0.20, abs=1e-4)
    assert frontier["volatility"].is_monotonic_increasing