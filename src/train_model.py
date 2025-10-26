# src/train_model.py
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from preprocess_utils import feature_engineer
import os

DATA_PATH = "../data/chennai_traffic_data.csv"
MODEL_DIR = "../model/saved_models"
os.makedirs(MODEL_DIR, exist_ok=True)

def load_data(path=DATA_PATH):
    df = pd.read_csv(path, parse_dates=True, low_memory=False)
    # Try coerce datetimes
    for col in ['Date', 'Time', 'Time Taken (hh:mm)']:
        if col in df.columns:
            try:
                df[col] = pd.to_datetime(df[col], errors='coerce')
            except Exception:
                pass
    return df

def train():
    df = load_data()
    # Feature engineering (fit encoders)
    df_fe, features, encoders = feature_engineer(df, fit_encoders=None)

    # Drop rows with missing target
    df_fe = df_fe.dropna(subset=['Traffic Rate (%)', 'time_taken_mins'])
    X = df_fe[features]
    y_traffic = df_fe['Traffic Rate (%)'].astype(float)
    y_time = df_fe['time_taken_mins'].astype(float)

    X_train, X_test, yt_train, yt_test, ytt_train, ytt_test = train_test_split(
        X, y_traffic, y_time, test_size=0.2, random_state=42
    )

    # Train two regressors (traffic rate and time)
    traffic_model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    time_model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)

    traffic_model.fit(X_train, yt_train)
    time_model.fit(X_train, ytt_train)

    # Evaluate
    def summarize(name, model, X_test, y_true):
        preds = model.predict(X_test)
        mae = mean_absolute_error(y_true, preds)
        mse = mean_squared_error(y_true, preds)
        r2 = r2_score(y_true, preds)
        print(f"{name} MAE: {mae:.3f}, MSE: {mse:.3f}, R2: {r2:.3f}")
        return {'mae': mae, 'mse': mse, 'r2': r2}

    print("Evaluation:")
    traffic_metrics = summarize("TrafficRate", traffic_model, X_test, yt_test)
    time_metrics = summarize("TimeTaken(mins)", time_model, X_test, ytt_test)

    # Save models and encoders
    joblib.dump(traffic_model, f"{MODEL_DIR}/traffic_model.joblib")
    joblib.dump(time_model, f"{MODEL_DIR}/time_model.joblib")
    joblib.dump(encoders, f"{MODEL_DIR}/encoders.joblib")

    # Save features list for use in app
    joblib.dump(features, f"{MODEL_DIR}/features.joblib")
    print("Saved models to", MODEL_DIR)

if __name__ == "__main__":
    train()
