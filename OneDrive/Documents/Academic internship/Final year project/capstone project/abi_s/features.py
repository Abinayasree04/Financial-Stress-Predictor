"""
features.py
-----------
Extracts two feature sets per customer:

  1. Behavioral (Dense) features  – per-customer aggregates
  2. Sequential (Transformer)     – fixed-length transaction sequences

Both sets are returned as numpy arrays ready for model training/inference.
"""

import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import joblib

MODELS_DIR   = "models"
SEQ_LEN      = 30          # transactions per sequence (pad / truncate)

# columns that form each time-step of the sequence
SEQ_FEATURE_COLS = [
    "Total Spent_scaled",
    "Account Balance_scaled",
    "Annual Income_scaled",
    "Risk_Score_scaled",
    "Category_encoded",
    "Payment Method_encoded",
    "Location_encoded",
]


def _behavioral_features(grp: pd.DataFrame) -> np.ndarray:
    """Compute per-customer behavioral aggregates from one customer's rows."""
    income          = grp["Annual Income"].iloc[0]
    total_spent     = grp["Total Spent"].sum()
    avg_balance     = grp["Account Balance"].mean()
    min_balance     = grp["Account Balance"].min()
    balance_std     = grp["Account Balance"].std(ddof=0)
    spending_vol    = grp["Total Spent"].std(ddof=0)
    n_txn           = len(grp)
    debt            = grp["Total Debt"].iloc[0]
    credit_score    = grp["Credit Score"].iloc[0]
    avg_risk        = grp["Risk_Score"].mean()
    dependents      = grp["Dependents"].iloc[0]
    age             = grp["Age"].iloc[0]

    savings_ratio   = (income - total_spent) / (income + 1e-9)
    debt_ratio      = debt / (income + 1e-9)

    # date span in months
    dates = pd.to_datetime(grp["Transaction Date"])
    date_span_months = max(
        (dates.max() - dates.min()).days / 30.0, 1.0
    )
    txn_freq = n_txn / date_span_months          # transactions per month

    # balance trend: slope of balance over time
    balance_vals = grp["Account Balance"].values
    x = np.arange(len(balance_vals))
    if len(x) > 1:
        bal_trend = np.polyfit(x, balance_vals, 1)[0]
    else:
        bal_trend = 0.0

    return np.array([
        income,
        total_spent,
        avg_balance,
        min_balance,
        balance_std,
        spending_vol,
        txn_freq,
        savings_ratio,
        debt_ratio,
        debt,
        credit_score,
        avg_risk,
        dependents,
        age,
        bal_trend,
    ], dtype=np.float32)


def _sequence_features(grp: pd.DataFrame, seq_len: int) -> np.ndarray:
    """
    Build a (seq_len, n_features) array from a customer's transactions.
    Truncate to last seq_len rows or zero-pad at the start if shorter.
    """
    available = [c for c in SEQ_FEATURE_COLS if c in grp.columns]
    seq = grp[available].values.astype(np.float32)

    n, f = seq.shape
    if n >= seq_len:
        return seq[-seq_len:]          # keep the most recent
    else:
        pad = np.zeros((seq_len - n, f), dtype=np.float32)
        return np.vstack([pad, seq])   # zero-pad at the start


def build_features(df: pd.DataFrame,
                   fit_scaler: bool = True,
                   seq_len: int = SEQ_LEN):
    """
    Parameters
    ----------
    df         : preprocessed DataFrame (output of preprocess.load_and_preprocess)
    fit_scaler : True  → fit & save behavioral scaler (training)
                 False → load saved scaler (inference)
    seq_len    : sequence length for the Transformer branch

    Returns
    -------
    X_seq   : (n_customers, seq_len, n_seq_features)
    X_beh   : (n_customers, n_beh_features)
    y       : (n_customers,)  binary stress label
    user_df : customer-level DataFrame with Customer ID and stress label
    """
    os.makedirs(MODELS_DIR, exist_ok=True)

    seq_list, beh_list, labels, user_ids = [], [], [], []

    for cust_id, grp in df.groupby("Customer ID", sort=False):
        grp = grp.sort_values("Transaction Date")

        beh  = _behavioral_features(grp)
        seq  = _sequence_features(grp, seq_len)
        label = int(grp["stress_label"].iloc[0])   # same per customer

        beh_list.append(beh)
        seq_list.append(seq)
        labels.append(label)
        user_ids.append(cust_id)

    X_beh = np.array(beh_list, dtype=np.float32)
    X_seq = np.array(seq_list, dtype=np.float32)
    y     = np.array(labels,   dtype=np.int32)

    # ── scale behavioral features ─────────────────────────────────────────
    beh_scaler = StandardScaler()
    if fit_scaler:
        X_beh = beh_scaler.fit_transform(X_beh)
        joblib.dump(beh_scaler,
                    os.path.join(MODELS_DIR, "beh_scaler.pkl"))
    else:
        sc_path = os.path.join(MODELS_DIR, "beh_scaler.pkl")
        if os.path.exists(sc_path):
            beh_scaler = joblib.load(sc_path)
            X_beh = beh_scaler.transform(X_beh)

    user_df = pd.DataFrame({
        "Customer ID": user_ids,
        "stress_label": y,
    })

    print(f"[features] Customers processed : {len(user_ids)}")
    print(f"[features] X_seq  shape        : {X_seq.shape}")
    print(f"[features] X_beh  shape        : {X_beh.shape}")
    print(f"[features] y      shape        : {y.shape}")
    print(f"[features] Stress ratio        : {y.mean():.2%}\n")

    return X_seq, X_beh, y, user_df


# ── feature names (must match _behavioral_features order) ─────────────────
BEHAVIORAL_FEATURE_NAMES = [
    "Annual Income",
    "Total Spent",
    "Avg Account Balance",
    "Min Account Balance",
    "Balance Std Dev",
    "Spending Volatility",
    "Transaction Frequency (mo)",
    "Savings Ratio",
    "Debt-to-Income Ratio",
    "Total Debt",
    "Credit Score",
    "Avg Risk Score",
    "Dependents",
    "Age",
    "Balance Trend",
]


if __name__ == "__main__":
    from preprocess import load_and_preprocess
    df = load_and_preprocess()
    X_seq, X_beh, y, user_df = build_features(df)
    print(user_df.head())
