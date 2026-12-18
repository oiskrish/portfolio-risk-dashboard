"""Risk measures: daily returns, volatility, correlation."""
import numpy as np


TRADING_DAYS = 252


def daily_returns(prices):
    """Simple daily return: (today - yesterday) / yesterday."""
    return prices.pct_change().dropna()


def annualized_volatility(returns, periods_per_year=TRADING_DAYS):
    """Standard deviation of daily returns, scaled up to one year."""
    return returns.std() * np.sqrt(periods_per_year)


def correlation_matrix(returns):
    """Correlation between every pair of tickers' daily returns."""
    return returns.corr()