import pandas as pd
import numpy as np
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from datetime import datetime, timedelta

def generate_future_features(start_date, end_date):
    dates = pd.date_range(start=start_date, end=end_date)
    df = pd.DataFrame({'Date': dates})
    df['Day_of_Week'] = df['Date'].dt.dayofweek
    df['is_weekend'] = df['Day_of_Week'].apply(lambda x: 1 if x >= 5 else 0)
    return df

def forecast():
    # Load data
    df = pd.read_excel('data.xlsx')
    df['Date'] = pd.to_datetime(df['Date'])
    df = df.set_index('Date').sort_index()
    
    # Ensure daily frequency
    df = df.asfreq('D')
    
    targets = [
        'General_Medicine_Total_Visits',
        'Orthopaedics_Total_Visits',
        'Ophthalmology_Total_Visits',
        'Dermatology_Total_Visits',
        'All_OPDs_Total_Visits'
    ]
    
    forecast_start = '2026-01-01'
    forecast_end = '2026-06-30'
    future_df = generate_future_features(forecast_start, forecast_end)
    
    final_results = future_df[['Date']].copy()
    
    for col in targets:
        series = df[col].fillna(0)
        
        # 1. SARIMA
        try:
            sarima_model = SARIMAX(series, order=(1, 1, 1), seasonal_order=(1, 1, 1, 7))
            sarima_res = sarima_model.fit(disp=False)
            sarima_forecast = sarima_res.forecast(steps=len(future_df))
            final_results[f'{col}_SARIMA'] = sarima_forecast.values
        except Exception as e:
            print(f"SARIMA failed for {col}: {e}")
            final_results[f'{col}_SARIMA'] = np.nan

        # 2. Exponential Smoothing (ETS)
        try:
            ets_model = ExponentialSmoothing(series, trend='add', seasonal='add', seasonal_periods=7)
            ets_res = ets_model.fit()
            ets_forecast = ets_res.forecast(steps=len(future_df))
            final_results[f'{col}_ETS'] = ets_forecast.values
        except Exception as e:
            print(f"ETS failed for {col}: {e}")
            final_results[f'{col}_ETS'] = np.nan

        # ML Features
        X_train = df[['Day_of_Week', 'is_weekend']].fillna(0)
        y_train = series
        X_test = future_df[['Day_of_Week', 'is_weekend']]

        # 3. Random Forest
        try:
            rf = RandomForestRegressor(n_estimators=100, random_state=42)
            rf.fit(X_train, y_train)
            final_results[f'{col}_RandomForest'] = rf.predict(X_test)
        except Exception as e:
            print(f"RandomForest failed for {col}: {e}")
            final_results[f'{col}_RandomForest'] = np.nan

        # 4. Linear Regression
        try:
            lr = LinearRegression()
            lr.fit(X_train, y_train)
            final_results[f'{col}_LinearRegression'] = lr.predict(X_test)
        except Exception as e:
            print(f"LinearRegression failed for {col}: {e}")
            final_results[f'{col}_LinearRegression'] = np.nan

    final_results.to_csv('forecast_results.csv', index=False)
    print("Forecast completed and saved to forecast_results.csv")

if __name__ == '__main__':
    forecast()
