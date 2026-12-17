"""Hourly UTC market data and rolling-origin forecasts."""
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error

FIELDS = ["demand_mw", "price", "temperature_c", "wind_mw"]
MODELS = ["Ridge", "LightGBM", "XGBoost", "SARIMA", "Yesterday"]


def demo():
    rng = np.random.default_rng(42)
    t = pd.date_range("2025-01-01", periods=365*24, freq="h", tz="UTC")
    n = len(t)
    cycle = (t.hour - 9) * np.pi / 12
    temp = 22 - 10*np.cos(t.dayofyear*2*np.pi/365) + 4*np.sin(cycle) + rng.normal(size=n)
    wind = np.maximum(0, 550 + 230*np.sin(np.arange(n)/40) + rng.normal(0, 70, n))
    demand = (4200 + 480*np.sin(cycle) + 56*abs(temp-20)
              - 420*(t.weekday >= 5) + rng.normal(0, 90, n))
    price = 36 + .034*(demand-wind-3700) + rng.normal(0, 5, n)
    return pd.DataFrame(dict(timestamp=t, demand_mw=demand, price=price,
                             temperature_c=temp, wind_mw=wind)).round(3)


def clean(raw):
    missing = set(["timestamp", *FIELDS]) - set(raw)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    df = raw[["timestamp", *FIELDS]].copy()
    df.timestamp = pd.to_datetime(df.timestamp, utc=True, format="mixed", errors="coerce")
    if df.timestamp.isna().any() or (df.timestamp != df.timestamp.dt.floor("h")).any():
        raise ValueError("Timestamps must be valid whole UTC hours.")
    df[FIELDS] = df[FIELDS].apply(pd.to_numeric, errors="coerce")
    df = df.drop_duplicates().set_index("timestamp").sort_index()
    if df.index.has_duplicates:
        raise ValueError("Conflicting readings at the same hour.")
    if len(df) < 24*35 or not df.index.equals(pd.date_range(df.index[0], periods=len(df), freq="h")):
        raise ValueError("Provide at least 35 days of consecutive hourly readings without gaps.")
    if not np.isfinite(df.values).all() or (df.demand_mw <= 0).any() or (df.wind_mw < 0).any():
        raise ValueError("Check missing numbers, nonpositive demand or negative wind output.")
    return df, {"hours": len(df), "duplicates_removed": len(raw)-len(df),
                "negative_prices": int((df.price < 0).sum()),
                "constant_columns": list(df.columns[df.nunique() == 1])}


def features(df):
    t = pd.date_range(df.index[0], periods=len(df)+24, freq="h")
    x = pd.DataFrame(index=t)
    for name, phase in [("daily", t.hour/24), ("weekly", (24*t.weekday+t.hour)/168),
                        ("annual", t.dayofyear/365.25)]:
        x[name+"_sin"] = np.sin(2*np.pi*phase)
        x[name+"_cos"] = np.cos(2*np.pi*phase)
    x["weekend"] = (t.weekday >= 5).astype(int)
    for lag in [24, 48, 168]:
        for col in FIELDS:
            x[f"{col}_{lag}"] = df[col].reindex(t).shift(lag)
    return x.iloc[168:]


def estimator(name):
    if name == "Ridge":
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        from sklearn.linear_model import Ridge
        return make_pipeline(StandardScaler(), Ridge(alpha=10))
    if name == "LightGBM":
        from lightgbm import LGBMRegressor
        return LGBMRegressor(n_estimators=80, n_jobs=2, random_state=42, verbosity=-1)
    if name == "XGBoost":
        from xgboost import XGBRegressor
        return XGBRegressor(n_estimators=80, max_depth=4, n_jobs=2, random_state=42)
    raise ValueError(name)


def predict(y, x, model):
    if model == "Yesterday":
        return y.iloc[-24:].to_numpy()
    if model == "SARIMA":
        from statsmodels.tsa.statespace.sarimax import SARIMAX
        fit = SARIMAX(y.iloc[-672:].to_numpy(), order=(1,0,0),
                      seasonal_order=(0,1,0,24)).fit(disp=False)
        if not fit.mle_retvals["converged"]:
            raise ValueError("SARIMA did not converge. Try another model.")
        return fit.forecast(24)
    train = x.loc[:y.index[-1]]
    return estimator(model).fit(train, y.loc[train.index]).predict(x.iloc[-24:])


def forecast(df, model, days):
    if model not in MODELS or days not in range(1, min(30, len(df)//24-14)+1):
        raise ValueError("Choose a listed model and leave at least 14 days for training.")
    x = features(df)
    folds = []
    for i in range(days, -1, -1):
        cut = len(df)-24*i
        available = x.iloc[:cut+24-168]
        block = pd.DataFrame(index=available.index[-24:])
        for col in FIELDS[:2]:
            history = df[col].iloc[:cut]
            block[col+"_forecast"] = predict(history, available, model)
            block[col+"_baseline"] = history.iloc[-24:].values
            block[col] = df[col].reindex(block.index)
        folds.append(block)
    result = pd.concat(folds)
    result.index.name = "timestamp"
    if not np.isfinite(result.filter(regex="_forecast$")).all().all():
        raise ValueError("Nonfinite forecast.")
    test = result.iloc[:-24]
    scores = {}
    for col in FIELDS[:2]:
        y = test[col]
        pred = test[col+"_forecast"]
        scores[col] = dict(MAE=float(mean_absolute_error(y, pred)),
                           RMSE=float(np.sqrt(mean_squared_error(y, pred))),
                           yesterday_MAE=float(mean_absolute_error(y, test[col+"_baseline"])))
    return result, scores


def simulate(result, edge=5., fee=1., strategy="Spread"):
    """One unit per hour, synthetic contract struck at yesterday's price."""
    if edge < 0 or fee < 0 or strategy not in ("Spread", "Long", "Flat"):
        raise ValueError("Invalid trading assumptions")
    b = result.dropna(subset=["price"]).copy()
    delta = b.price_forecast - b.price_baseline
    b["position"] = (np.sign(delta).where(delta.abs() > edge + fee, 0)
                     if strategy == "Spread" else int(strategy == "Long"))
    b["net"] = b.position*(b.price-b.price_baseline) - fee*b.position.abs()
    b["equity"] = b.net.cumsum()
    b["drawdown"] = b.equity - b.equity.cummax().clip(lower=0)
    return b


