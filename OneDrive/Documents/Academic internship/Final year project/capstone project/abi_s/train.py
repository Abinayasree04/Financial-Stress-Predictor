"""
train.py
--------
Trains the hybrid Transformer + Dense model, saves weights and
test splits for the evaluation script.
"""

import os
import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint

from preprocess import load_and_preprocess
from features  import build_features
from model     import build_model

MODELS_DIR   = "models"
RANDOM_STATE = 42


def train():
    os.makedirs(MODELS_DIR, exist_ok=True)

    # ── 1. load & preprocess ───────────────────────────────────────────────
    print("=" * 60)
    print("STEP 1 – Preprocessing …")
    df = load_and_preprocess(fit_encoders=True)

    # ── 2. feature engineering ─────────────────────────────────────────────
    print("STEP 2 – Feature engineering …")
    X_seq, X_beh, y, user_df = build_features(df, fit_scaler=True)

    # ── 3. train / test split ──────────────────────────────────────────────
    print("STEP 3 – Splitting data …")
    (X_seq_tr, X_seq_te,
     X_beh_tr, X_beh_te,
     y_tr,     y_te) = train_test_split(
        X_seq, X_beh, y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    print(f"  Train: {len(y_tr)} customers | Test: {len(y_te)} customers")
    print(f"  Stress rate  – train: {y_tr.mean():.2%}  test: {y_te.mean():.2%}")

    # persist test sets for evaluate.py
    np.save(os.path.join(MODELS_DIR, "X_seq_test.npy"), X_seq_te)
    np.save(os.path.join(MODELS_DIR, "X_beh_test.npy"), X_beh_te)
    np.save(os.path.join(MODELS_DIR, "y_test.npy"),     y_te)

    # ── 4. build model ─────────────────────────────────────────────────────
    print("STEP 4 – Building model …")
    model = build_model(
        seq_len         = X_seq.shape[1],
        n_seq_features  = X_seq.shape[2],
        n_beh_features  = X_beh.shape[1],
        embed_dim       = 64,
        num_heads       = 4,
        ff_dim          = 128,
        num_transformer_blocks = 2,
        dropout_rate    = 0.2,
    )
    model.summary()

    # ── 5. callbacks ───────────────────────────────────────────────────────
    callbacks = [
        EarlyStopping(
            monitor="val_auc", mode="max",
            patience=10, restore_best_weights=True, verbose=1
        ),
        ReduceLROnPlateau(
            monitor="val_loss", factor=0.5,
            patience=5, min_lr=1e-6, verbose=1
        ),
        ModelCheckpoint(
            filepath=os.path.join(MODELS_DIR, "stress_model_best.keras"),
            monitor="val_auc", mode="max",
            save_best_only=True, verbose=1
        ),
    ]

    # ── 6. train ───────────────────────────────────────────────────────────
    print("STEP 5 – Training …")
    history = model.fit(
        {"seq_input": X_seq_tr, "beh_input": X_beh_tr},
        y_tr,
        validation_data=(
            {"seq_input": X_seq_te, "beh_input": X_beh_te},
            y_te,
        ),
        epochs=60,
        batch_size=32,
        callbacks=callbacks,
        verbose=1,
    )

    # ── 7. save final model ────────────────────────────────────────────────
    final_path = os.path.join(MODELS_DIR, "stress_model.keras")
    model.save(final_path)
    print(f"\n✅  Model saved → {final_path}")

    # ── 8. quick final metrics ─────────────────────────────────────────────
    results = model.evaluate(
        {"seq_input": X_seq_te, "beh_input": X_beh_te},
        y_te, verbose=0
    )
    metric_names = model.metrics_names
    print("\nTest-set metrics:")
    for name, val in zip(metric_names, results):
        print(f"  {name:12s}: {val:.4f}")

    return model, history


if __name__ == "__main__":
    train()
