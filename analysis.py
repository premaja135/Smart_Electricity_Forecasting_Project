from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

DATA = Path("data")
OUT = Path("reports")
OUT.mkdir(exist_ok=True)

hourly = pd.read_csv(DATA / "AEP_cleaned_hourly.csv", parse_dates=["Datetime"])
daily = pd.read_csv(DATA / "AEP_daily.csv", parse_dates=["Date"])
weekly = pd.read_csv(DATA / "AEP_weekly.csv", parse_dates=["Week_Ending"])

print("HOURLY DATASET")
print(hourly[["AEP_MW"]].describe())
print("\nDAILY DATASET")
print(daily.head())
print("\nWEEKLY DATASET")
print(weekly.head())

# Hourly demand trend: sample one week for readability
sample = hourly.iloc[:24*7]
plt.figure(figsize=(12, 5))
plt.plot(sample["Datetime"], sample["AEP_MW"])
plt.title("AEP Electricity Demand - First 7 Days")
plt.xlabel("Datetime")
plt.ylabel("Demand (MW)")
plt.xticks(rotation=30)
plt.tight_layout()
plt.savefig(OUT / "hourly_sample.png", dpi=150)
plt.close()

# Average demand by hour of day
hour_profile = hourly.groupby("Hour")["AEP_MW"].mean()
plt.figure(figsize=(10, 4))
hour_profile.plot(kind="line", marker="o")
plt.title("Average Electricity Demand by Hour")
plt.xlabel("Hour of Day")
plt.ylabel("Average Demand (MW)")
plt.grid(alpha=.25)
plt.tight_layout()
plt.savefig(OUT / "average_by_hour.png", dpi=150)
plt.close()

# Daily average demand over first 90 days
plt.figure(figsize=(12, 4))
plt.plot(daily["Date"].iloc[:90], daily["Average_Demand_MW"].iloc[:90])
plt.title("Daily Average Electricity Demand - First 90 Days")
plt.xlabel("Date")
plt.ylabel("Average Demand (MW)")
plt.xticks(rotation=30)
plt.tight_layout()
plt.savefig(OUT / "daily_sample.png", dpi=150)
plt.close()

# Weekly average demand over first 52 weeks
plt.figure(figsize=(12, 4))
plt.plot(weekly["Week_Ending"].iloc[:52], weekly["Average_Demand_MW"].iloc[:52])
plt.title("Weekly Average Electricity Demand - First 52 Weeks")
plt.xlabel("Week Ending")
plt.ylabel("Average Demand (MW)")
plt.xticks(rotation=30)
plt.tight_layout()
plt.savefig(OUT / "weekly_sample.png", dpi=150)
plt.close()

print("\nCharts saved in reports/ folder.")
