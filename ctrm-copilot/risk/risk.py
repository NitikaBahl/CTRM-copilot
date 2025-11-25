import numpy as np
import pandas as pd

def historical_var(returns: pd.Series, level: float = 0.95) -> float:
    """
    Historical Value-at-Risk (VaR) using the percentile method.
    Returns a positive number representing the loss threshold.
    """
    returns = returns.dropna()

    # Sort from worst loss to highest return
    sorted_rets = returns.sort_values()

    # Index for (1 - confidence level)
    idx = int((1 - level) * len(sorted_rets))

    # VaR is the *loss*, so take negative of the return
    var = -sorted_rets.iloc[idx]

    return var


def compute_volatility(returns: pd.Series, window: int = 30) -> float:
    """
    Computes rolling annualized volatility:
    std(returns) * sqrt(252 trading days).
    Returns a single latest value.
    """
    returns = returns.dropna()
    rolling_std = returns.rolling(window).std()

    # Annualize
    vol = rolling_std.iloc[-1] * (252 ** 0.5)

    return vol


def simple_exposure_metrics(close_series: pd.Series) -> dict:
    """
    Basic exposure statistics for a commodity:
    - mean return
    - std dev
    - max drawdown
    """
    returns = close_series.pct_change().dropna()

    mean_ret = returns.mean()
    std_ret = returns.std()

    # Maximum drawdown
    peak = close_series.cummax()
    drawdown = (close_series / peak) - 1
    max_drawdown = drawdown.min()

    return {
        "mean_return": float(mean_ret),
        "std_return": float(std_ret),
        "max_drawdown": float(max_drawdown)
    }
