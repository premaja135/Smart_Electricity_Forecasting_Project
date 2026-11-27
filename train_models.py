
from pathlib import Path
import joblib
import pandas as pd

DATA = Path("data")
MODELS = Path("models")


def make_next_features(next_date, history, frequency, artifact):
    features = {}

    # Calendar features
    if frequency == "hourly":
        features["hour"] = next_date.hour
        features["dayofweek"] = next_date.dayofweek
        features["month"] = next_date.month
        features["dayofyear"] = next_date.dayofyear

    elif frequency == "daily":
        features["dayofweek"] = next_date.dayofweek
        features["month"] = next_date.month
        features["dayofyear"] = next_date.dayofyear

    else:
        features["weekofyear"] = int(next_date.isocalendar().week)
        features["month"] = next_date.month

    # Previous demand values
    for lag in artifact["lags"]:
        features[f"lag_{lag}"] = history[-lag]

    # Rolling averages
    for window in artifact["windows"]:
        features[f"rolling_mean_{window}"] = (
            sum(history[-window:]) / window
        )

    return pd.DataFrame(
        [[features[column] for column in artifact["feature_columns"]]],
        columns=artifact["feature_columns"]
    )


def forecast_demand(frequency, periods):
    files = {
        "hourly": ("AEP_cleaned_hourly.csv", "Datetime", "AEP_MW"),
        "daily": ("AEP_daily.csv", "Date", "Average_Demand_MW"),
        "weekly": ("AEP_weekly.csv", "Week_Ending", "Average_Demand_MW")
    }

    if frequency not in files:
        raise ValueError("Frequency must be hourly, daily, or weekly.")

    if periods < 1:
        raise ValueError("Periods must be at least 1.")

    filename, date_column, target = files[frequency]

    df = pd.read_csv(DATA / filename)
    df[date_column] = pd.to_datetime(df[date_column])
    df = df.sort_values(date_column)

    history = df[target].astype(float).tolist()
    last_date = df[date_column].iloc[-1]

    artifact = joblib.load(
        MODELS / f"{frequency}_best_model.joblib"
    )

    model = artifact["model"]
    results = []

    for _ in range(periods):

        if frequency == "hourly":
            next_date = last_date + pd.Timedelta(hours=1)

        elif frequency == "daily":
            next_date = last_date + pd.Timedelta(days=1)

        else:
            next_date = last_date + pd.Timedelta(days=7)

        X_next = make_next_features(
            next_date, history, frequency, artifact
        )

        prediction = float(model.predict(X_next)[0])

        results.append({
            "date": next_date.strftime("%Y-%m-%d %H:%M"),
            "predicted_demand_mw": round(prediction, 2)
        })

        history.append(prediction)
        last_date = next_date

    return results
