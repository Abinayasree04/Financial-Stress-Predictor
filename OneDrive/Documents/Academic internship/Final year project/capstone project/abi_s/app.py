"""
app.py
------
Streamlit dashboard for the Financial Stress Predictor.

Features
────────
• Upload custom transactions CSV  (or use the default dataset)
• Per-user stress probability + risk tier (Low / Medium / High / Critical)
• SHAP waterfall chart for any selected user
• Personalised financial advice based on the risk tier
• Balance trend chart for selected users
• Portfolio-level risk distribution bar chart
"""

import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")   # non-interactive backend for Streamlit
import seaborn as sns
import shap
import streamlit as st
import joblib

# ── page config ───────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Financial Stress Predictor",
    page_icon="💰",
    layout="wide",
)

# ── paths ─────────────────────────────────────────────────────────────────
MODELS_DIR       = "models"
DEFAULT_CSV_PATH = os.path.join("data", "spending_patterns_training.csv")
MODEL_PATH       = os.path.join(MODELS_DIR, "stress_model.keras")

RISK_LABELS = {0: "Low Risk", 1: "Moderate Risk", 2: "High Risk", 3: "Critical Risk"}

# ── advice bank ───────────────────────────────────────────────────────────
ADVICE = {
    "Low Risk": [
        "💚 Great job! Your finances look healthy.",
        "📈 Consider increasing your investment contributions.",
        "🏦 Build a 6-month emergency fund if you haven't already.",
        "📊 Review subscriptions annually to avoid lifestyle creep.",
    ],
    "Moderate Risk": [
        "🟡 Your finances are manageable but need attention.",
        "✂️ Identify and reduce discretionary spending (dining, hobbies).",
        "📅 Create a monthly budget and track it weekly.",
        "💳 Avoid new credit card debt; pay more than the minimum.",
        "🎯 Set a short-term savings goal (₹ 50 000 in 3 months).",
    ],
    "High Risk": [
        "🟠 Financial stress detected. Act now before it worsens.",
        "🚨 Cut non-essential expenses immediately (entertainment, dining).",
        "📞 Contact a nonprofit credit counsellor for a debt management plan.",
        "💰 Explore side income: freelancing, part-time work, selling assets.",
        "🔒 Freeze new credit applications until debt is under control.",
        "📉 Negotiate lower interest rates or consolidate high-interest debt.",
    ],
    "Critical Risk": [
        "🔴 CRITICAL: Immediate financial intervention required.",
        "🆘 Consult a certified financial planner or debt counsellor today.",
        "🏛️ Explore government welfare schemes / employer assistance programs.",
        "⚠️ Do NOT take additional loans — focus on reducing existing debt.",
        "📋 List every liability; negotiate payment plans with creditors.",
        "🧾 Track every rupee spent daily with a zero-based budget.",
        "🤝 Seek support from family or community financial assistance programs.",
    ],
}

# ── model / encoder cache ─────────────────────────────────────────────────
@st.cache_resource
def load_model():
    import tensorflow as tf
    if not os.path.exists(MODEL_PATH):
        return None
    return tf.keras.models.load_model(MODEL_PATH)


@st.cache_resource
def load_artifacts():
    arts = {}
    from sklearn.preprocessing import LabelEncoder, StandardScaler

    # numerical scaler
    p = os.path.join(MODELS_DIR, "num_scaler.pkl")
    arts["num_scaler"] = joblib.load(p) if os.path.exists(p) else None

    # behavioral scaler
    p = os.path.join(MODELS_DIR, "beh_scaler.pkl")
    arts["beh_scaler"] = joblib.load(p) if os.path.exists(p) else None

    # label encoders
    from preprocess import CATEGORICAL_COLS
    for col in CATEGORICAL_COLS:
        fname = f"le_{col.replace(' ', '_')}.pkl"
        p = os.path.join(MODELS_DIR, fname)
        arts[f"le_{col}"] = joblib.load(p) if os.path.exists(p) else None

    return arts


# ── preprocessing helper ──────────────────────────────────────────────────
def preprocess_uploaded(df: pd.DataFrame, arts: dict) -> pd.DataFrame:
    """Run the saved encoders / scaler on an uploaded DataFrame."""
    from preprocess import CATEGORICAL_COLS, NUMERICAL_COLS, BINARY_MAP, LABEL_MAP

    df = df.copy()

    # rename if needed
    if "Financial_Stress_Label" in df.columns:
        df.rename(columns={"Financial_Stress_Label": "stress_label_raw"}, inplace=True)

    if "stress_label_raw" in df.columns:
        df["stress_label"] = df["stress_label_raw"].map(BINARY_MAP).fillna(0).astype(int)
        df["stress_level"]  = df["stress_label_raw"].map(LABEL_MAP).fillna(0).astype(int)
    else:
        df["stress_label"] = 0
        df["stress_level"] = 0

    df["Transaction Date"] = pd.to_datetime(df["Transaction Date"], errors="coerce")
    df.sort_values(["Customer ID", "Transaction Date"], inplace=True)
    df.reset_index(drop=True, inplace=True)

    # numerics
    for col in NUMERICAL_COLS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
            df[col].fillna(df[col].median(), inplace=True)

    # encode categoricals
    for col in CATEGORICAL_COLS:
        if col not in df.columns:
            df[f"{col}_encoded"] = 0
            continue
        le = arts.get(f"le_{col}")
        if le is not None:
            known = set(le.classes_)
            df[col] = df[col].astype(str).apply(
                lambda x: x if x in known else le.classes_[0]
            )
            df[f"{col}_encoded"] = le.transform(df[col])
        else:
            df[f"{col}_encoded"] = 0

    # scale numerics
    existing_num = [c for c in NUMERICAL_COLS if c in df.columns]
    sc = arts.get("num_scaler")
    if sc is not None:
        try:
            vals = sc.transform(df[existing_num])
        except Exception:
            vals = df[existing_num].values
    else:
        vals = df[existing_num].values

    for i, col in enumerate(existing_num):
        df[f"{col}_scaled"] = vals[:, i]

    return df


# ── feature engineering helper ────────────────────────────────────────────
def get_features(df: pd.DataFrame, arts: dict):
    """Return X_seq, X_beh, y, user_df – same as features.build_features."""
    from features import (
        _behavioral_features, _sequence_features,
        SEQ_LEN, BEHAVIORAL_FEATURE_NAMES,
    )

    seq_list, beh_list, labels, user_ids = [], [], [], []

    for cust_id, grp in df.groupby("Customer ID", sort=False):
        grp  = grp.sort_values("Transaction Date")
        beh  = _behavioral_features(grp)
        seq  = _sequence_features(grp, SEQ_LEN)
        lbl  = int(grp["stress_label"].iloc[0])

        beh_list.append(beh)
        seq_list.append(seq)
        labels.append(lbl)
        user_ids.append(cust_id)

    X_beh = np.array(beh_list, dtype=np.float32)
    X_seq = np.array(seq_list, dtype=np.float32)
    y     = np.array(labels,   dtype=np.int32)

    sc = arts.get("beh_scaler")
    if sc is not None:
        try:
            X_beh = sc.transform(X_beh)
        except Exception:
            pass

    user_df = pd.DataFrame({"Customer ID": user_ids, "stress_label": y})
    return X_seq, X_beh, y, user_df


# ── SHAP helper ───────────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def compute_shap(_model, _X_seq_bg, _X_beh_bg, _X_beh_explain):
    """KernelExplainer on the behavioral branch (cached)."""
    seq_mean = _X_seq_bg.mean(axis=0, keepdims=True)

    def predict_fn(X_beh_in):
        seq_rep = np.repeat(seq_mean, len(X_beh_in), axis=0)
        return _model.predict(
            {"seq_input": seq_rep, "beh_input": X_beh_in.astype(np.float32)},
            verbose=0,
        ).flatten()

    background  = shap.kmeans(_X_beh_bg, min(10, len(_X_beh_bg)))
    explainer   = shap.KernelExplainer(predict_fn, background)
    shap_vals   = explainer.shap_values(
        _X_beh_explain, nsamples=80, silent=True
    )
    return shap_vals, explainer.expected_value


# ── risk tier assignment ───────────────────────────────────────────────────
def assign_risk_tier(prob: float) -> str:
    if prob < 0.30:
        return "Low Risk"
    elif prob < 0.55:
        return "Moderate Risk"
    elif prob < 0.75:
        return "High Risk"
    else:
        return "Critical Risk"


TIER_COLOR = {
    "Low Risk":      "#27ae60",
    "Moderate Risk": "#f39c12",
    "High Risk":     "#e67e22",
    "Critical Risk": "#c0392b",
}

# ══════════════════════════════════════════════════════════════════════════
#  MAIN APP
# ══════════════════════════════════════════════════════════════════════════
def main():
    # ── header ─────────────────────────────────────────────────────────────
    st.markdown(
        """
        <h1 style='text-align:center; color:#2c3e50;'>
            💰 Financial Stress Predictor
        </h1>
        <p style='text-align:center; color:#7f8c8d; font-size:16px;'>
            Upload transaction data → get per-user stress risk scores,
            SHAP feature explanations, and personalised financial advice.
        </p>
        <hr>
        """,
        unsafe_allow_html=True,
    )

    # ── sidebar ────────────────────────────────────────────────────────────
    with st.sidebar:
        st.image(
            "https://img.icons8.com/color/96/money-bag.png", width=80
        )
        st.title("Controls")

        uploaded = st.file_uploader(
            "Upload your transactions CSV", type=["csv"]
        )
        st.markdown("---")
        threshold = st.slider(
            "Stress probability threshold", 0.20, 0.80, 0.50, 0.05,
            help="Customers above this value are classified as stressed."
        )
        st.markdown("---")
        n_sample_users = st.slider(
            "Users to show in trend chart", 3, 10, 5
        )
        st.markdown("---")
        st.markdown("**Model status**")

    # ── load model & artifacts ─────────────────────────────────────────────
    model = load_model()
    arts  = load_artifacts()

    with st.sidebar:
        if model is not None:
            st.success("✅ Model loaded")
        else:
            st.error("❌ Model not found.\nRun `python main.py` first.")
            st.stop()

    # ── load data ──────────────────────────────────────────────────────────
    if uploaded is not None:
        raw_df = pd.read_csv(uploaded)
        st.sidebar.success(f"Loaded uploaded file ({len(raw_df):,} rows)")
    elif os.path.exists(DEFAULT_CSV_PATH):
        raw_df = pd.read_csv(DEFAULT_CSV_PATH)
        st.sidebar.info(f"Using default dataset ({len(raw_df):,} rows)")
    else:
        st.error("No data found. Upload a CSV or run `python main.py` first.")
        st.stop()

    # ── 0. dataset preview ─────────────────────────────────────────────────
    with st.expander("📋 Dataset Preview", expanded=False):
        st.dataframe(raw_df.head(50), use_container_width=True)
        c1, c2, c3 = st.columns(3)
        c1.metric("Total Rows",      f"{len(raw_df):,}")
        c2.metric("Unique Customers", f"{raw_df['Customer ID'].nunique():,}")
        if "Financial_Stress_Label" in raw_df.columns:
            c3.metric("Stress Categories",
                      str(raw_df["Financial_Stress_Label"].nunique()))

    # ── preprocess & features ──────────────────────────────────────────────
    with st.spinner("Preprocessing and extracting features …"):
        df      = preprocess_uploaded(raw_df, arts)
        X_seq, X_beh, y, user_df = get_features(df, arts)

    # ── predict ────────────────────────────────────────────────────────────
    with st.spinner("Running model predictions …"):
        probs = model.predict(
            {"seq_input": X_seq, "beh_input": X_beh}, verbose=0
        ).flatten()

    user_df["Stress Probability"] = probs
    user_df["Risk Tier"] = user_df["Stress Probability"].apply(assign_risk_tier)
    user_df["Stressed (pred)"] = (probs >= threshold).astype(int)

    # merge original label text
    label_map_rev = {
        "Low Risk": 0, "Moderate Risk": 0,
        "High Risk": 1, "Critical Risk": 1,
    }
    if "Financial_Stress_Label" in raw_df.columns:
        true_labels = (
            raw_df.groupby("Customer ID")["Financial_Stress_Label"]
            .first().reset_index()
            .rename(columns={"Financial_Stress_Label": "True Label"})
        )
        user_df = user_df.merge(true_labels, on="Customer ID", how="left")

    st.markdown("---")

    # ── 1. risk summary table ──────────────────────────────────────────────
    st.subheader("📊 User Risk Summary")

    display_df = user_df.copy()
    display_df["Stress Probability"] = display_df["Stress Probability"].map(
        lambda p: f"{p:.1%}"
    )

    def color_tier(val):
        return f"color: {TIER_COLOR.get(val, '#000')}; font-weight: bold"

    styled = display_df.style.applymap(color_tier, subset=["Risk Tier"])
    st.dataframe(styled, use_container_width=True, height=300)

    # ── 2. portfolio risk distribution ─────────────────────────────────────
    st.markdown("---")
    st.subheader("📈 Portfolio Risk Distribution")

    tier_counts = user_df["Risk Tier"].value_counts().reindex(
        ["Low Risk", "Moderate Risk", "High Risk", "Critical Risk"], fill_value=0
    )

    col_chart, col_stats = st.columns([2, 1])
    with col_chart:
        fig, ax = plt.subplots(figsize=(8, 4))
        colors = [TIER_COLOR[t] for t in tier_counts.index]
        bars = ax.bar(tier_counts.index, tier_counts.values, color=colors,
                      edgecolor="white", linewidth=1.5)
        for bar, val in zip(bars, tier_counts.values):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.5, str(val),
                    ha="center", va="bottom", fontweight="bold")
        ax.set_title("Predicted Risk Tier Distribution", fontsize=13)
        ax.set_ylabel("Number of Customers")
        ax.set_xlabel("Risk Tier")
        ax.spines[["top", "right"]].set_visible(False)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    with col_stats:
        st.markdown("**Summary**")
        total = len(user_df)
        for tier, cnt in tier_counts.items():
            pct = cnt / total * 100
            color = TIER_COLOR[tier]
            st.markdown(
                f"<span style='color:{color}; font-weight:bold'>"
                f"{tier}</span>: {cnt} ({pct:.1f}%)",
                unsafe_allow_html=True,
            )
        st.markdown("---")
        stressed_pct = (user_df["Stressed (pred)"] == 1).mean() * 100
        st.metric("Overall Stressed", f"{stressed_pct:.1f}%")

    # ── 3. balance trend chart ─────────────────────────────────────────────
    st.markdown("---")
    st.subheader("📉 Account Balance Trends")

    sample_users = user_df["Customer ID"].sample(
        min(n_sample_users, len(user_df)), random_state=1
    ).tolist()

    fig2, ax2 = plt.subplots(figsize=(12, 4))
    for uid in sample_users:
        grp = df[df["Customer ID"] == uid].sort_values("Transaction Date")
        tier = user_df.loc[user_df["Customer ID"] == uid, "Risk Tier"].values
        tier_str = tier[0] if len(tier) else "Unknown"
        ax2.plot(
            grp["Transaction Date"], grp["Account Balance"],
            label=f"{uid} ({tier_str})",
            color=TIER_COLOR.get(tier_str, "#888"),
            alpha=0.85, linewidth=1.6,
        )

    ax2.set_title("Account Balance Over Time (sample users)", fontsize=13)
    ax2.set_xlabel("Date")
    ax2.set_ylabel("Account Balance (₹)")
    ax2.legend(fontsize=8, loc="upper left")
    ax2.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    st.pyplot(fig2)
    plt.close()

    # ── 4. per-user deep dive ──────────────────────────────────────────────
    st.markdown("---")
    st.subheader("🔍 Individual Customer Deep Dive")

    selected_user = st.selectbox(
        "Select a customer to analyse:",
        options=user_df["Customer ID"].tolist(),
    )

    if selected_user:
        idx = user_df.index[user_df["Customer ID"] == selected_user][0]
        row = user_df.iloc[idx]
        prob = float(row["Stress Probability"].strip("%")) / 100 \
               if isinstance(row["Stress Probability"], str) \
               else float(row["Stress Probability"])

        # re-fetch raw prob
        prob_raw = probs[idx]
        tier = assign_risk_tier(prob_raw)

        col_a, col_b, col_c = st.columns(3)
        col_a.metric("Customer ID",        selected_user)
        col_b.metric("Stress Probability", f"{prob_raw:.1%}")
        col_c.metric("Risk Tier",          tier)

        # true label if available
        if "True Label" in user_df.columns:
            true_lbl = row.get("True Label", "—")
            st.markdown(
                f"**Actual label in dataset:** "
                f"<span style='color:{TIER_COLOR.get(true_lbl, '#555')}; "
                f"font-weight:bold'>{true_lbl}</span>",
                unsafe_allow_html=True,
            )

        # ── SHAP waterfall ─────────────────────────────────────────────────
        st.markdown("#### 🧠 SHAP Feature Contributions")
        from features import BEHAVIORAL_FEATURE_NAMES

        with st.spinner("Computing SHAP values (may take ~30 s) …"):
            try:
                bg_size = min(80, len(X_beh))
                ex_row  = X_beh[[idx]]
                shap_vals, base_val = compute_shap(
                    model,
                    X_seq[:bg_size],
                    X_beh[:bg_size],
                    ex_row,
                )

                sv = shap_vals[0] if shap_vals.ndim > 1 else shap_vals
                shap_exp = shap.Explanation(
                    values=sv,
                    base_values=float(base_val),
                    data=ex_row[0],
                    feature_names=BEHAVIORAL_FEATURE_NAMES,
                )

                fig3, ax3 = plt.subplots(figsize=(9, 5))
                shap.plots.waterfall(shap_exp, max_display=12, show=False)
                plt.title(
                    f"SHAP Waterfall – {selected_user} ({tier})",
                    fontsize=12, pad=10
                )
                plt.tight_layout()
                st.pyplot(plt.gcf())
                plt.close("all")

                # feature contribution table
                contrib_df = pd.DataFrame({
                    "Feature":      BEHAVIORAL_FEATURE_NAMES,
                    "SHAP Value":   sv,
                    "Impact":       ["⬆️ increases stress" if v > 0
                                     else "⬇️ reduces stress" for v in sv],
                }).sort_values("SHAP Value", key=abs, ascending=False)
                st.dataframe(contrib_df, use_container_width=True)

            except Exception as e:
                st.warning(f"SHAP computation failed: {e}")

        # ── personalised advice ────────────────────────────────────────────
        st.markdown("#### 💡 Personalised Financial Advice")
        advice_list = ADVICE.get(tier, ADVICE["Moderate Risk"])
        color = TIER_COLOR[tier]

        st.markdown(
            f"<div style='background:{color}22; border-left:4px solid {color}; "
            f"padding:14px; border-radius:6px;'>"
            f"<b style='color:{color}; font-size:16px;'>{tier}</b>"
            f"</div>",
            unsafe_allow_html=True,
        )
        st.markdown("")
        for tip in advice_list:
            st.markdown(f"- {tip}")

        # ── individual transaction history ─────────────────────────────────
        st.markdown("#### 🧾 Recent Transaction History")
        usr_txns = (
            df[df["Customer ID"] == selected_user]
            .sort_values("Transaction Date", ascending=False)
            [["Transaction Date", "Category", "Item",
              "Total Spent", "Account Balance",
              "Payment Method", "Location"]]
            .head(20)
        )
        st.dataframe(usr_txns, use_container_width=True)

    # ── 5. category spending breakdown ────────────────────────────────────
    st.markdown("---")
    st.subheader("🛒 Category Spending Breakdown")

    if selected_user:
        cat_df = (
            df[df["Customer ID"] == selected_user]
            .groupby("Category")["Total Spent"]
            .sum()
            .sort_values(ascending=False)
        )
        fig4, ax4 = plt.subplots(figsize=(9, 4))
        cat_df.plot(kind="barh", ax=ax4,
                    color=sns.color_palette("Spectral", len(cat_df)))
        ax4.set_title(f"Spending by Category – {selected_user}", fontsize=12)
        ax4.set_xlabel("Total Spent (₹)")
        ax4.spines[["top", "right"]].set_visible(False)
        plt.tight_layout()
        st.pyplot(fig4)
        plt.close()

    # ── footer ─────────────────────────────────────────────────────────────
    st.markdown("---")
    st.markdown(
        "<p style='text-align:center; color:#aaa; font-size:13px;'>"
        "Financial Stress Predictor · Transformer + Dense Hybrid Model · "
        "SHAP Explainability · Built with Streamlit"
        "</p>",
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
