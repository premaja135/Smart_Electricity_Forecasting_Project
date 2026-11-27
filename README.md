# Smart Electricity Consumption Forecasting Using Machine Learning

## Dataset
This project uses the uploaded `AEP_hourly.csv` file. It contains hourly electricity demand in megawatts (MW).

## Prepared files
- `data/AEP_hourly.csv` — original uploaded data
- `data/AEP_cleaned_hourly.csv` — cleaned continuous hourly series with calendar features
- `data/AEP_daily.csv` — daily average demand and total energy
- `data/AEP_weekly.csv` — weekly average demand and total energy

## Data preparation notes
- Repeated timestamps were grouped and their demand values averaged.
- Missing hourly timestamps were inserted and interpolated by time.
- Daily and weekly total energy is the sum of hourly demand values, expressed in MWh.
- Daily/weekly average demand is expressed in MW.
- This is a historical demand dataset; the demand series does not itself contain weather or tariff data.

## Run in VS Code (Windows PowerShell)
1. Extract this ZIP.
2. Open the extracted `Smart_Electricity_Forecasting_Project` folder in VS Code.
3. Open Terminal > New Terminal.
4. Create a virtual environment:
   `python -m venv venv`
5. Activate it:
   `.\\venv\\Scripts\\Activate.ps1`
   If PowerShell blocks activation, run:
   `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser`
   Then activate again.
6. Install packages:
   `python -m pip install -r requirements.txt`
7. Start the dashboard:
   `python app.py`
8. Open the local address shown in the terminal (usually http://127.0.0.1:5000).

## Forecasting
The dashboard trains separate models for hourly, daily, and weekly data. It compares Linear Regression, Decision Tree, Random Forest and XGBoost using a chronological holdout (not a random split). Forecasts are recursive and should be treated as estimates, not guaranteed future demand.

## Important
The project code is prepared for learning. Run it on your computer and review the printed evaluation metrics before presenting results. Do not claim a model is accurate without checking its holdout metrics.
