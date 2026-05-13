"""
preprocess.py
-------------
Loads the raw spending_patterns_training.csv, cleans it,
encodes categoricals, scales numerics, and saves all
transformers to models/ for use at inference time.
"""

import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
import joblib

# ── paths ──────────────────────────────────────────────────────────────────
DATA_PATH   = os.path.join("data", "spending_patterns_training.csv")
MODELS_DIR  = "models"

# stress label → binary integer
LABEL_MAP = {
    "Low Risk":      0,
    "Moderate Risk": 1,
    "High Risk":     2,
    "Critical Risk": 3,
}

# for binary classification we collapse to stressed / not-stressed
BINARY_MAP = {
    "Low Risk":      0,
    "Moderate Risk": 0,
    "High Risk":     1,
    "Critical Risk": 1,
}

CATEGORICAL_COLS = [
    "Gender", "Occupation", "Education", "Marital Status",
    "City Tier", "Category", "Item", "Payment Method", "Location",
]

NUMERICAL_COLS = [
    "Age", "Dependents", "Annual Income", "Total Debt",
    "Credit Score", "Account Balance", "Quantity",
    "Price Per Unit", "Total Spent", "Risk_Score",
]


def load_and_preprocess(data_path: str = DATA_PATH,
                        fit_encoders: bool = True) -> pd.DataFrame:
    """
    Load raw CSV, clean, encode, and scale.

    Parameters
    ----------
    data_path   : path to the CSV file
    fit_encoders: True  → fit & save encoders (training pipeline)
                  False → load saved encoders (inference pipeline)

    Returns
    -------
    Cleaned and encoded DataFrame with extra columns:
        stress_label  (0 = low/moderate, 1 = high/critical)
        <col>_encoded for every categorical column
        <col>_scaled  for every numerical column
    """
    os.makedirs(MODELS_DIR, exist_ok=True)

    # ── 1. load ───────────────────────────────────────────────────────────
    print(f"[preprocess] Loading data from {data_path} …")
    df = pd.read_csv(data_path)
    print(f"[preprocess] Raw shape: {df.shape}")

    # ── 2. rename for convenience ─────────────────────────────────────────
    df.rename(columns={"Financial_Stress_Label": "stress_label_raw"}, inplace=True)

    # ── 3. parse date & sort ──────────────────────────────────────────────
    df["Transaction Date"] = pd.to_datetime(df["Transaction Date"], errors="coerce")
    df.sort_values(["Customer ID", "Transaction Date"], inplace=True)
    df.reset_index(drop=True, inplace=True)

    # ── 4. missing values ─────────────────────────────────────────────────
    for col in NUMERICAL_COLS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
            df[col].fillna(df[col].median(), inplace=True)

    for col in CATEGORICAL_COLS:
        if col in df.columns:
            df[col].fillna(df[col].mode()[0], inplace=True)

    # ── 5. binary stress label ────────────────────────────────────────────
    df["stress_label"] = df["stress_label_raw"].map(BINARY_MAP).fillna(0).astype(int)
    df["stress_level"]  = df["stress_label_raw"].map(LABEL_MAP).fillna(0).astype(int)

    # ── 6. encode categoricals ────────────────────────────────────────────
    encoders = {}
    for col in CATEGORICAL_COLS:
        if col not in df.columns:
            continue
        le = LabelEncoder()
        if fit_encoders:
            df[f"{col}_encoded"] = le.fit_transform(df[col].astype(str))
            joblib.dump(le, os.path.join(MODELS_DIR, f"le_{col.replace(' ', '_')}.pkl"))
        else:
            le_path = os.path.join(MODELS_DIR, f"le_{col.replace(' ', '_')}.pkl")
            if os.path.exists(le_path):
                le = joblib.load(le_path)
                # handle unseen labels gracefully
                known = set(le.classes_)
                df[col] = df[col].astype(str).apply(
                    lambda x: x if x in known else le.classes_[0]
                )
                df[f"{col}_encoded"] = le.transform(df[col])
            else:
                df[f"{col}_encoded"] = 0
        encoders[col] = le

    # ── 7. scale numerics ─────────────────────────────────────────────────
    scaler = StandardScaler()
    existing_num = [c for c in NUMERICAL_COLS if c in df.columns]
    if fit_encoders:
        scaled_vals = scaler.fit_transform(df[existing_num])
        joblib.dump(scaler, os.path.join(MODELS_DIR, "num_scaler.pkl"))
    else:
        sc_path = os.path.join(MODELS_DIR, "num_scaler.pkl")
        if os.path.exists(sc_path):
            scaler = joblib.load(sc_path)
            scaled_vals = scaler.transform(df[existing_num])
        else:
            scaled_vals = df[existing_num].values

    for i, col in enumerate(existing_num):
        df[f"{col}_scaled"] = scaled_vals[:, i]

    print(f"[preprocess] Processed shape: {df.shape}")
    print(f"[preprocess] Stress label distribution:\n{df['stress_label'].value_counts()}\n")
    return df


if __name__ == "__main__":
    df = load_and_preprocess()
    print(df.head(3))
