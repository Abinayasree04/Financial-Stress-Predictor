"""
main.py
-------
End-to-end pipeline orchestrator.
Run:  python main.py
"""

import time


def main():
    start = time.time()
    print("\n" + "🔷 " * 20)
    print("  FINANCIAL STRESS PREDICTOR  –  TRAINING PIPELINE")
    print("🔷 " * 20 + "\n")

    # ── Step 1: Preprocess ─────────────────────────────────────────────────
    print("── STEP 1 / 4 : Preprocessing data ──────────────────────────────")
    from preprocess import load_and_preprocess
    df = load_and_preprocess(fit_encoders=True)

    # ── Step 2: Feature Engineering ───────────────────────────────────────
    print("── STEP 2 / 4 : Engineering features ────────────────────────────")
    from features import build_features
    X_seq, X_beh, y, user_df = build_features(df, fit_scaler=True)

    # ── Step 3: Train ─────────────────────────────────────────────────────
    print("── STEP 3 / 4 : Training model ───────────────────────────────────")
    from train import train
    model, history = train()

    # ── Step 4: Evaluate ──────────────────────────────────────────────────
    print("── STEP 4 / 4 : Evaluating model ─────────────────────────────────")
    from evaluate import evaluate
    acc, prec, rec, f1, auc = evaluate()

    elapsed = time.time() - start
    print(f"\n✅  Pipeline complete in {elapsed:.1f}s")
    print("\n" + "=" * 60)
    print("  To launch the Streamlit app, run:")
    print()
    print("      streamlit run app.py")
    print()
    print("  Then upload any transactions CSV (or use the default dataset)")
    print("  to get per-user stress predictions + SHAP explanations.")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
