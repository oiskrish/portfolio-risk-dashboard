"""Portfolio math and optimization."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize


TRADING_DAYS = 252


def annualized_mean_returns(returns, periods_per_year=TRADING_DAYS):
    """Average daily return of each stock, scaled up to one year."""
    return returns.mean() * periods_per_year


def annualized_covariance(returns, periods_per_year=TRADING_DAYS):
    """Covariance matrix of daily returns, scaled up to one year."""
    return returns.cov() * periods_per_year


def portfolio_return(weights, mean_returns):
    """Expected yearly return of the portfolio: w . mu"""
    return float(np.dot(weights, mean_returns))


def portfolio_volatility(weights, cov_matrix):
    """Yearly volatility of the portfolio: sqrt(w^T Sigma w)"""
    w = np.asarray(weights)
    return float(np.sqrt(w @ np.asarray(cov_matrix) @ w))


def sharpe_ratio(weights, mean_returns, cov_matrix, risk_free_rate=0.04):
    """Extra return per unit of risk: (return - risk-free-rate) / volatility"""
    excess = portfolio_return(weights, mean_returns) - risk_free_rate
    return excess / portfolio_volatility(weights, cov_matrix)


def min_variance_portfolio(cov_matrix):
    """Weights with the lowest possible volatility (no short selling)."""
    n = len(cov_matrix)
    start = np.full(n, 1/n)         # first guess: equal weights
    bounds = [(0.0, 1.0)] * n       # each weight between 0% and 100%
    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1}] # weights add to 1

    result = minimize(portfolio_volatility, start, args=(cov_matrix,),
                      method="SLSQP", bounds=bounds, constraints=constraints)
    if not result.success:
        raise RuntimeError(f"Optimizer failed: {result.message}")
    return pd.Series(result.x, index=cov_matrix.index)


def max_sharpe_portfolio(mean_returns, cov_matrix, risk_free_rate=0.04):
    """Weights with the highest Sharpe ratio (no short selling)"""
    n = len(cov_matrix)
    start = np.full(n, 1 / n)
    bounds = [(0.0, 1.0)] * n
    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1}]

    def negative_sharpe(w):
        return -sharpe_ratio(w, mean_returns, cov_matrix, risk_free_rate)

    result = minimize(negative_sharpe, start, method="SLSQP",
                      bounds=bounds, constraints=constraints) 

    if not result.success:
        raise RuntimeError(f"Optimizer failed: {result.message}")
    return pd.Series(result.x, index=cov_matrix.index)


def efficient_frontier(mean_returns, cov_matrix, n_points=50):
    """Lowest possible volatility for each target return (no short selling).
    Targets run from the min-variance portfolio's return up to the
    highest single-stock return. Returns one row per point.
    """
    n = len(cov_matrix)
    start = np.full(n, 1/n)
    bounds = [(0.0, 1.0)] * n

    low = portfolio_return(min_variance_portfolio(cov_matrix), mean_returns)
    high = float(np.max(mean_returns))

    rows = []
    for target in np.linspace(low, high, n_points):
        constraints = [
            {"type": "eq", "fun": lambda w: np.sum(w) - 1},
            {"type": "eq", "fun": lambda w: portfolio_return(w, mean_returns) - target},
        ]
        result = minimize(portfolio_volatility, start, args=(cov_matrix,),
                          method="SLSQP", bounds=bounds, constraints=constraints)

        if result.success:
            row={"return": target, "volatility": result.fun}
            row.update(zip(cov_matrix.index, result.x))
            rows.append(row)
    return pd.DataFrame(rows)
