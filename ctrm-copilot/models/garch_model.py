# models/garch_model.py
import numpy as np

def compute_garch_volatility(returns, p=1, q=1):
    """
    Compute conditional volatility using arch package if available.
    Returns: dict with 'annualized_vol' (last value) and 'series' (cond_vol times)
    If arch not available or fails, returns None.
    """
    try:
        from arch import arch_model
    except Exception:
        return None

    try:
        # arch expects demeaned returns (in decimal), use mean=0 drift
        am = arch_model(returns * 100, vol="GARCH", p=p, q=q, dist="normal", mean="Zero")
        res = am.fit(disp="off")
        cond_vol = res.conditional_volatility / 100.0  # convert back to decimal (since we scaled)
        # annualize (daily -> *sqrt(252))
        ann_vol = cond_vol * (252 ** 0.5)
        return {"series": ann_vol, "annualized_vol": float(ann_vol.iloc[-1])}
    except Exception:
        return None
