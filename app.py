
from pathlib import Path
import pandas as pd
from flask import Flask, render_template, jsonify
from forecast import forecast_demand

app = Flask(__name__)

DATA = Path("data")
REPORTS = Path("reports")


def load_csv(path, date_col):
    df = pd.read_csv(path)
    df[date_col] = pd.to_datetime(df[date_col])
    return df
@app.route("/")
def dashboard():

    hourly = load_csv(DATA / "AEP_cleaned_hourly.csv", "Datetime")
    daily = load_csv(DATA / "AEP_daily.csv", "Date")
    weekly = load_csv(DATA / "AEP_weekly.csv", "Week_Ending")

    summary = {
        "records": int(len(hourly)),
        "average": round(float(hourly["AEP_MW"].mean()), 2),
        "peak": round(float(hourly["AEP_MW"].max()), 2),
        "minimum": round(float(hourly["AEP_MW"].min()), 2),
    }

    hourly_sample = hourly.tail(24 * 14)
    daily_sample = daily.tail(90)
    weekly_sample = weekly.tail(52)

    hourly_profile = hourly.groupby("Hour")["AEP_MW"].mean()

    metrics = []
    metric_file = REPORTS / "model_comparison.csv"

    if metric_file.exists():
        metrics = (
            pd.read_csv(metric_file)
            .round(3)
            .to_dict(orient="records")
        )

    # Generate future electricity-demand forecasts
    hourly_forecast = forecast_demand("hourly", 24)
    daily_forecast = forecast_demand("daily", 7)
    weekly_forecast = forecast_demand("weekly", 4)

    return render_template(
        "dashboard.html",
        summary=summary,

        hourly_labels=hourly_sample["Datetime"].dt.strftime(
            "%Y-%m-%d %H:%M"
        ).tolist(),
        hourly_values=hourly_sample["AEP_MW"].round(2).tolist(),

        daily_labels=daily_sample["Date"].dt.strftime(
            "%Y-%m-%d"
        ).tolist(),
        daily_values=daily_sample["Average_Demand_MW"].round(2).tolist(),

        weekly_labels=weekly_sample["Week_Ending"].dt.strftime(
            "%Y-%m-%d"
        ).tolist(),
        weekly_values=weekly_sample["Average_Demand_MW"].round(2).tolist(),

        profile_labels=[str(x) for x in hourly_profile.index],
        profile_values=hourly_profile.round(2).tolist(),

        metrics=metrics,

        hourly_forecast=hourly_forecast,
        daily_forecast=daily_forecast,
        weekly_forecast=weekly_forecast
    )


@app.route("/api/forecast/<frequency>")
def forecast_api(frequency):

    periods = {
        "hourly": 24,
        "daily": 7,
        "weekly": 4
    }

    if frequency not in periods:
        return jsonify({
            "error": "Use hourly, daily, or weekly."
        }), 400

    predictions = forecast_demand(
        frequency,
        periods[frequency]
    )

    return jsonify({
        "frequency": frequency,
        "predictions": predictions
    })


@app.route("/health")
def health():
    return jsonify({"status": "ok"})


if __name__ == "__main__":

    if not (DATA / "AEP_cleaned_hourly.csv").exists():
        raise SystemExit("Run python preprocess.py first.")

    app.run(debug=True)
