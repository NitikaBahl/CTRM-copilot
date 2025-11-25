import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from statsmodels.tsa.holtwinters import ExponentialSmoothing

def train_rf_forecaster(df_feat: pd.DataFrame, n_forecast: int = 7):
    """
    Trains a RandomForest model using lag features.
    Returns (trained_model, forecast_list)
    """
    X = df_feat.drop(columns=['Close'])
    y = df_feat['Close']

    # Train-test split without shuffling (time-series)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, shuffle=False, test_size=0.15
    )

    model = RandomForestRegressor(
        n_estimators=200,
        random_state=42
    )
    model.fit(X_train, y_train)

    # Prepare iterative forecasting
    last_row = X.iloc[-1:].copy().values.flatten()
    preds = []

    for _ in range(n_forecast):
        pred = model.predict(last_row.reshape(1, -1))[0]
        preds.append(pred)

        # Roll features: shift right → lag_2 becomes lag_3
        new_feats = np.roll(last_row, 1)
        new_feats[0] = pred  # new lag_1 value

        last_row = new_feats

    return model, preds


def train_es_forecast(series: pd.Series, n_forecast: int = 7):
    """
    Holt-Winters Exponential Smoothing forecast
    Simple, fast and works well for short-term commodity prediction.
    """
    model = ExponentialSmoothing(series, trend="add", seasonal=None)
    fit = model.fit(optimized=True)

    fcst = fit.forecast(n_forecast)
    return fit, fcst.tolist()
