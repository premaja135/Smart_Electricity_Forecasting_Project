
from pathlib import Path
import joblib
import pandas as pd

DATA = Path("data")
MODELS = Path("models")


def forecast_demand(frequency, periods):

    files = {
        "hourly": ("AEP_cleaned_hourly.csv", "Datetime", "AEP_MW"),
        "daily": ("AEP_daily.csv", "Date", "Average_Demand_MW"),
        "weekly": ("AEP_weekly.csv", "Week_Ending", "Average_Demand_MW")
    }

    if frequency not in files:
        raise ValueError("Use hourly, daily, or weekly.")

    if periods < 1:
        raise ValueError("Periods must be at least 1.")

    filename, date_col, target = files[frequency]

    df = pd.read_csv(DATA / filename)
    df[date_col] = pd.to_datetime(df[date_col])
    df = df.sort_values(date_col)

    history = df[target].astype(float).tolist()
    last_date = df[date_col].iloc[-1]

    # Load the saved model information
    artifact = joblib.load(
        MODELS / f"{frequency}_best_model.joblib"
    )

    model = artifact["model"]
    lags = artifact["lags"]
    windows = artifact["windows"]
    feature_columns = artifact["feature_columns"]

    results = []

    for _ in range(periods):

        # Calculate the next date
        if frequency == "hourly":
            next_date = last_date + pd.Timedelta(hours=1)

        elif frequency == "daily":
            next_date = last_date + pd.Timedelta(days=1)

        else:
            next_date = last_date + pd.Timedelta(days=7)

        # Create calendar features
        features = {}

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
            features["weekofyear"] = int(
                next_date.isocalendar().week
            )
            features["month"] = next_date.month

        # Create lag features
        for lag in lags:
            features[f"lag_{lag}"] = history[-lag]

        # Create rolling average features
        for window in windows:
            features[f"rolling_mean_{window}"] = (
                sum(history[-window:]) / window
            )

        # Keep the same feature order used during training
        X_next = pd.DataFrame(
            [[features[column] for column in feature_columns]],
            columns=feature_columns
        )

        # Predict electricity demand
        prediction = float(model.predict(X_next)[0])

        history.append(prediction)

        results.append({
            "date": next_date.strftime("%Y-%m-%d %H:%M"),
            "predicted_demand_mw": round(prediction, 2)
        })

        last_date = next_date

    return results
