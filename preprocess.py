from pathlib import Path
import pandas as pd

DATA = Path("data")
source = DATA / "AEP_hourly.csv"
if not source.exists():
    raise FileNotFoundError(f"Dataset not found: {source}")

df = pd.read_csv(source)
df["Datetime"] = pd.to_datetime(df["Datetime"], errors="coerce")
df["AEP_MW"] = pd.to_numeric(df["AEP_MW"], errors="coerce")
df = df.dropna(subset=["Datetime", "AEP_MW"]).sort_values("Datetime")

duplicate_rows = int(df.duplicated("Datetime", keep=False).sum())
series = df.groupby("Datetime")["AEP_MW"].mean().sort_index()

full_index = pd.date_range(series.index.min(), series.index.max(), freq="h")
missing_hours = len(full_index.difference(series.index))
series = series.reindex(full_index)
series.index.name = "Datetime"
series = series.interpolate(method="time").ffill().bfill()

hourly = series.to_frame().reset_index()
hourly["Hour"] = hourly["Datetime"].dt.hour
hourly["Day"] = hourly["Datetime"].dt.day
hourly["DayOfWeek"] = hourly["Datetime"].dt.dayofweek
hourly["Month"] = hourly["Datetime"].dt.month
hourly["Year"] = hourly["Datetime"].dt.year
hourly["IsWeekend"] = (hourly["DayOfWeek"] >= 5).astype(int)
hourly["Date"] = hourly["Datetime"].dt.date.astype(str)
hourly.to_csv(DATA / "AEP_cleaned_hourly.csv", index=False)

daily = series.resample("D").agg(["mean", "sum", "min", "max"])
daily.columns = ["Average_Demand_MW", "Total_Energy_MWh",
                 "Minimum_Demand_MW", "Maximum_Demand_MW"]
daily.index.name = "Date"
daily.to_csv(DATA / "AEP_daily.csv")

weekly = series.resample("W-SUN").agg(["mean", "sum", "min", "max"])
weekly.columns = ["Average_Demand_MW", "Total_Energy_MWh",
                  "Minimum_Demand_MW", "Maximum_Demand_MW"]
weekly.index.name = "Week_Ending"
weekly.to_csv(DATA / "AEP_weekly.csv")

print("PREPROCESSING COMPLETED")
print(f"Original valid rows: {len(df):,}")
print(f"Duplicate timestamp rows combined: {duplicate_rows:,}")
print(f"Missing hourly timestamps interpolated: {missing_hours:,}")
print(f"Hourly rows: {len(hourly):,}")
print(f"Daily rows: {len(daily):,}")
print(f"Weekly rows: {len(weekly):,}")
print("\nFiles saved:")
print("data/AEP_cleaned_hourly.csv")
print("data/AEP_daily.csv")
print("data/AEP_weekly.csv")
