import numpy as np
import pandas as pd 
import pytest


from src.risk import daily_returns, annualized_volatility, correlation_matrix


@pytest.fixture
def prices():
    dates = pd.date_range("2026-01-5", periods=4, freq="B")
    return pd.DataFrame({"A": [100, 110, 99, 99],
                         "B": [200, 210, 210, 199.5]}, index=dates)


def test_daily_returns(prices):
    r = daily_returns(prices)
    assert list(r["A"]) == pytest.approx([0.10, -0.10, 0.00])
    assert list(r["B"]) == pytest.approx([0.05, 0.00, -0.05])


def test_annualized_volatility(prices):
    vol = annualized_volatility(daily_returns(prices))
    assert vol["A"] == pytest.approx(0.10 * np.sqrt(252))
    assert vol["B"] == pytest.approx(0.05 * np.sqrt(252))


def test_correlation(prices):
    corr = correlation_matrix(daily_returns(prices))
    assert corr.loc["A", "B"] == pytest.approx(0.5)
    assert corr.loc["A", "A"] == pytest.approx(1.0)