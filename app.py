# app.py
import streamlit as st
import pandas as pd
import numpy as np
import joblib
from src.preprocess_utils import feature_engineer
from datetime import datetime

MODEL_DIR = "model/saved_models"

@st.cache_resource
def load_artifacts():
    traffic_model = joblib.load(f"{MODEL_DIR}/traffic_model.joblib")
    time_model = joblib.load(f"{MODEL_DIR}/time_model.joblib")
    encoders = joblib.load(f"{MODEL_DIR}/encoders.joblib")
    features = joblib.load(f"{MODEL_DIR}/features.joblib")
    return traffic_model, time_model, encoders, features

traffic_model, time_model, encoders, features = load_artifacts()

st.title("Road Traffic Predictor — Chennai")
st.write("Enter journey details to get predicted traffic rate and estimated travel time.")

# Load area lists from encoders
source_classes = list(encoders['source'].classes_)
dest_classes = list(encoders['dest'].classes_)

col1, col2 = st.columns(2)
with col1:
    source = st.selectbox("Source Area", options=source_classes)
with col2:
    destination = st.selectbox("Destination Area", options=dest_classes)

date_input = st.date_input("Date", value=datetime.today().date())
time_input = st.time_input("Time", value=datetime.now().time())

if st.button("Predict"):
    # build a single-row dataframe similar to training rows
    row = {
        'Date': pd.to_datetime(date_input),
        'Time': pd.to_datetime(str(time_input)).time(),
        'Source Area': source,
        'Destination Area': destination,
        'Time Taken (hh:mm)': np.nan
    }
    df_row = pd.DataFrame([row])
    df_fe, feat_cols, _ = feature_engineer(df_row, fit_encoders=encoders)
    X = df_fe[features].fillna(0)
    pred_traffic = traffic_model.predict(X)[0]
    pred_time_mins = time_model.predict(X)[0]

        # --- Display results ---
    st.subheader("🚦 Traffic Prediction Results")

    # 1. Show predicted traffic percentage
    st.metric("Predicted Traffic Rate", f"{pred_traffic:.1f}%")

    # 2. Determine traffic category
    if pred_traffic < 30:
        traffic_level = "🟢 Low Traffic"
        traffic_desc = "Roads are mostly clear. Expect smooth travel."
    elif 30 <= pred_traffic < 60:
        traffic_level = "🟡 Moderate Traffic"
        traffic_desc = "Some congestion expected, but travel is manageable."
    else:
        traffic_level = "🔴 High Traffic"
        traffic_desc = "Heavy congestion! Consider leaving earlier or taking an alternate route."

    st.write(f"### {traffic_level}")
    st.info(traffic_desc)

    # 3. Show estimated travel time
    hours = int(pred_time_mins // 60)
    mins = int(pred_time_mins % 60)
    st.metric("Estimated Travel Time", f"{hours}h {mins}m ({pred_time_mins:.0f} mins)")

