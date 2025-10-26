# src/preprocess_utils.py
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder

def parse_time_taken_to_minutes(s):
    import pandas as pd
    import numpy as np
    if pd.isna(s):
        return np.nan
    try:
        # Case 1: already a datetime object
        if isinstance(s, pd.Timestamp):
            return s.hour * 60 + s.minute
        # Case 2: string like "00:25" or "1:15"
        if isinstance(s, str) and ":" in s:
            h, m = s.split(":")[:2]
            return int(h) * 60 + int(m)
        # Case 3: timedelta (like 0 days 00:30:00)
        if isinstance(s, pd.Timedelta):
            return int(s.total_seconds() // 60)
        # Case 4: numeric or something else
        return float(s)
    except Exception:
        return np.nan


def feature_engineer(df, fit_encoders=None):
    df = df.copy()
    # Ensure datetime
    if 'Date' in df.columns and not pd.api.types.is_datetime64_any_dtype(df['Date']):
        df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
    if 'Time' in df.columns and not pd.api.types.is_datetime64_any_dtype(df['Time']):
        # If Time has only times, combine with a dummy date
        try:
            df['Time'] = pd.to_datetime(df['Time'], errors='coerce').dt.time
            df['datetime'] = df['Date'] + pd.to_timedelta(df['Time'].astype(str))
            df['datetime'] = pd.to_datetime(df['datetime'], errors='coerce')
        except Exception:
            df['datetime'] = pd.to_datetime(df['Date'], errors='coerce')
    else:
        df['datetime'] = df['Date']

    df['hour'] = df['datetime'].dt.hour.fillna(0).astype(int)
    df['minute'] = df['datetime'].dt.minute.fillna(0).astype(int)
    df['day_of_week'] = df['datetime'].dt.dayofweek.fillna(0).astype(int)  # Monday=0
    df['is_weekend'] = df['day_of_week'].isin([5,6]).astype(int)

    # cyclical encoding for hour
    df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
    df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)

    # convert time taken to minutes
    if 'Time Taken (hh:mm)' in df.columns:
        df['time_taken_mins'] = df['Time Taken (hh:mm)'].apply(parse_time_taken_to_minutes)

    # encode source/destination
    le_source = None
    le_dest = None
    if fit_encoders is None:
        le_source = LabelEncoder()
        le_dest = LabelEncoder()
        df['source_le'] = le_source.fit_transform(df['Source Area'].astype(str))
        df['dest_le']   = le_dest.fit_transform(df['Destination Area'].astype(str))
        encoders = {'source': le_source, 'dest': le_dest}
    else:
        le_source = fit_encoders['source']
        le_dest = fit_encoders['dest']
        df['source_le'] = le_source.transform(df['Source Area'].astype(str))
        df['dest_le']   = le_dest.transform(df['Destination Area'].astype(str))
        encoders = fit_encoders

    feature_cols = ['hour_sin','hour_cos','minute','day_of_week','is_weekend','source_le','dest_le']
    return df, feature_cols, encoders
