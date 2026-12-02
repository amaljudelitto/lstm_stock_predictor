import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import yfinance as yf

from indicators import add_indicators


def load_and_prepare_data(symbol: str, seq_len: int = 30, train_ratio: float = 0.8):
    raw_df = yf.download(
        symbol,
        period="2y",
        interval="1d",
        auto_adjust=False,
        progress=False,
    )
    if isinstance(raw_df.columns, pd.MultiIndex):
        raw_df.columns = raw_df.columns.get_level_values(0)

    required_cols = ["Open", "High", "Low", "Close", "Volume"]
    df = raw_df[required_cols].dropna().copy()
    df = add_indicators(df).dropna().copy()

    feature_columns = [
        "Open",
        "High",
        "Low",
        "Close",
        "Volume",
        "EMA20",
        "RSI",
        "MACD",
        "MACD_Signal",
        "HL_Range_Pct",
        "Rel_Volume",
    ]
    target_col = "Close"

    split_idx = int(len(df) * train_ratio)

    # Fit scalers strictly on training rows to prevent data leakage
    feature_scaler = StandardScaler()
    target_scaler = StandardScaler()

    feature_scaler.fit(df.iloc[:split_idx][feature_columns])
    target_scaler.fit(df.iloc[:split_idx][[target_col]])

    full_features = feature_scaler.transform(df[feature_columns])
    full_target = target_scaler.transform(df[[target_col]]).ravel()

    def make_windows(feat_arr, targ_arr):
        X_list, y_list = [], []
        for i in range(seq_len, len(feat_arr)):
            X_list.append(feat_arr[i - seq_len : i])
            y_list.append(targ_arr[i])
        return np.array(X_list), np.array(y_list)

    X_train, y_train = make_windows(
        full_features[:split_idx],
        full_target[:split_idx],
    )
    X_test, y_test = make_windows(
        full_features[split_idx - seq_len :],
        full_target[split_idx - seq_len :],
    )

    return df, X_train, y_train, X_test, y_test, target_scaler
