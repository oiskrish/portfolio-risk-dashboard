"""Download and load price data"""
import pandas as pd
import yfinance as yf
from pathlib import Path


BACKUP_PATH = Path(__file__).resolve().parent.parent / "data" / "prices_backup.csv"


def download_prices(tickers, start, end):
    """Return adjusted daily closes, one column per ticker.

    tickers: list of symbols, like ["AAPL", "MSFT"]
    start, end: "YYYY-MM-DD" strings (yfinance leaves the end date out)
    """
    data = yf.download(tickers, start=start, end=end,
                       auto_adjust=True, progress=False)
    if data.empty:
        raise ValueError(f"No price data came back for {tickers}")

    prices = data["Close"]
    if isinstance(prices, pd.Series):  # one ticker can come back as a Series
        prices = prices.to_frame(name=tickers[0])

    return prices.dropna(how="all")


def load_prices(tickers, start, end, backup_path=BACKUP_PATH):
    """Download prices and save a backup. If the download fails, use the backup."""
    backup_path = Path(backup_path)
    try:
        prices = download_prices(tickers, start, end)
        backup_path.parent.mkdir(parents=True, exist_ok=True)
        prices.to_csv(backup_path)
        return prices
    except Exception as err:
        print(f"Download failed ({err}). Using backup at {backup_path}")
        if not backup_path.exists():
            raise FileNotFoundError(f"No backup file at {backup_path}") from err
        prices = pd.read_csv(backup_path, index_col=0, parse_dates=True)
        keep = [t for t in tickers if t in prices.columns]
        return prices.loc[start:end, keep]