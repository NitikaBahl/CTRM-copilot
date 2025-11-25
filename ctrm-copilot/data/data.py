import yfinance as yf
import pandas as pd

# Default commodities for your app
DEFAULT_TICKERS = {
    "Crude Oil (CL=F)": "CL=F",
    "Gold (GC=F)": "GC=F",
    "Natural Gas (NG=F)": "NG=F"
}

def fetch_commodity(ticker: str, period: str = "2y", interval: str = "1d") -> pd.DataFrame:
    """
    Fetches OHLCV commodity data using yfinance.
    Handles tuple returns, missing columns, lowercase columns, and futures quirks.
    """

    raw = yf.download(ticker, period=period, interval=interval, progress=False)

    # Sometimes yfinance returns (data, meta) tuple → handle it
    if isinstance(raw, tuple):
        df = raw[0]
    else:
        df = raw

    if df is None or df.empty:
        raise ValueError(f"No data returned for ticker {ticker}")

    # Normalize column names (Open → open, Close → close)
    df.columns = [str(col).strip().lower() for col in df.columns]

    # Map possible column names to standard names
    rename_map = {}
    for col in df.columns:
        if "open" in col:
            rename_map[col] = "Open"
        elif "high" in col:
            rename_map[col] = "High"
        elif "low" in col:
            rename_map[col] = "Low"
        elif col == "close" or col == "adjclose" or "close" in col:
            rename_map[col] = "Close"
        elif "volume" in col:
            rename_map[col] = "Volume"

    df.rename(columns=rename_map, inplace=True)

    # Ensure Close exists
    if "Close" not in df.columns:
        raise ValueError("No usable Close price found for this commodity.")

    # Select only what exists
    keep_cols = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in df.columns]
    df = df[keep_cols]

    df.index = pd.to_datetime(df.index)
    df.sort_index(inplace=True)

    return df


def create_lag_features(df: pd.DataFrame, lags: int = 5) -> pd.DataFrame:
    """
    Creates lag features for ML forecasting (RandomForest).
    lag_1, lag_2, ..., lag_n + returns.
    """
    df_feat = df[['Close']].copy()

    for lag in range(1, lags + 1):
        df_feat[f'lag_{lag}'] = df_feat['Close'].shift(lag)

    df_feat['ret'] = df_feat['Close'].pct_change()
    df_feat.dropna(inplace=True)

    return df_feat

