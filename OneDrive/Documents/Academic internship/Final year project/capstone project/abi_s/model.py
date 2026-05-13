"""
model.py
--------
Hybrid deep learning model:
  • Transformer branch  → processes transaction sequences
  • Dense branch        → processes behavioral (aggregate) features

No LSTM / RNN / GRU layers are used anywhere.
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


# ── Transformer encoder block ──────────────────────────────────────────────
def transformer_encoder_block(x, embed_dim: int, num_heads: int,
                               ff_dim: int, dropout_rate: float = 0.1):
    """
    One Transformer encoder block:
        MultiHeadAttention → Add & Norm → FFN → Add & Norm
    Uses residual (skip) connections for training stability.
    """
    # ── self-attention ─────────────────────────────────────────────────────
    attn_output = layers.MultiHeadAttention(
        num_heads=num_heads, key_dim=embed_dim // num_heads
    )(x, x)
    attn_output = layers.Dropout(dropout_rate)(attn_output)
    x = layers.LayerNormalization(epsilon=1e-6)(x + attn_output)   # residual

    # ── feed-forward network ───────────────────────────────────────────────
    ffn = keras.Sequential([
        layers.Dense(ff_dim, activation="relu"),
        layers.Dropout(dropout_rate),
        layers.Dense(embed_dim),
    ])
    ffn_output = ffn(x)
    ffn_output = layers.Dropout(dropout_rate)(ffn_output)
    x = layers.LayerNormalization(epsilon=1e-6)(x + ffn_output)    # residual
    return x


def build_model(seq_len: int,
                n_seq_features: int,
                n_beh_features: int,
                embed_dim: int = 64,
                num_heads: int = 4,
                ff_dim: int = 128,
                num_transformer_blocks: int = 2,
                dropout_rate: float = 0.2) -> keras.Model:
    """
    Build and compile the hybrid model.

    Parameters
    ----------
    seq_len               : time-steps in each transaction sequence
    n_seq_features        : features per time-step
    n_beh_features        : size of the behavioral feature vector
    embed_dim             : projection dimension for the Transformer
    num_heads             : attention heads
    ff_dim                : inner FFN width
    num_transformer_blocks: stacked encoder blocks
    dropout_rate          : dropout probability throughout

    Returns
    -------
    Compiled keras.Model
    """

    # ── Sequence (Transformer) branch ──────────────────────────────────────
    seq_input = keras.Input(shape=(seq_len, n_seq_features),
                            name="seq_input")

    # project raw features → embed_dim
    x_seq = layers.Dense(embed_dim, activation="relu")(seq_input)

    # stack Transformer encoder blocks
    for _ in range(num_transformer_blocks):
        x_seq = transformer_encoder_block(
            x_seq, embed_dim, num_heads, ff_dim, dropout_rate
        )

    # pool over time axis → fixed-length vector
    x_seq = layers.GlobalAveragePooling1D()(x_seq)
    x_seq = layers.Dropout(dropout_rate)(x_seq)

    # ── Behavioral (Dense) branch ──────────────────────────────────────────
    beh_input = keras.Input(shape=(n_beh_features,), name="beh_input")

    x_beh = layers.Dense(64, activation="relu")(beh_input)
    x_beh = layers.BatchNormalization()(x_beh)
    x_beh = layers.Dropout(dropout_rate)(x_beh)

    x_beh = layers.Dense(32, activation="relu")(x_beh)
    x_beh = layers.BatchNormalization()(x_beh)
    x_beh = layers.Dropout(dropout_rate)(x_beh)

    # ── Fusion ─────────────────────────────────────────────────────────────
    merged = layers.concatenate([x_seq, x_beh])

    x = layers.Dense(64, activation="relu")(merged)
    x = layers.Dropout(dropout_rate)(x)
    x = layers.Dense(32, activation="relu")(x)
    x = layers.Dropout(dropout_rate / 2)(x)

    output = layers.Dense(1, activation="sigmoid", name="output")(x)

    # ── Compile ────────────────────────────────────────────────────────────
    model = keras.Model(
        inputs=[seq_input, beh_input],
        outputs=output,
        name="FinancialStressPredictor"
    )

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="binary_crossentropy",
        metrics=[
            "accuracy",
            keras.metrics.AUC(name="auc"),
            keras.metrics.Precision(name="precision"),
            keras.metrics.Recall(name="recall"),
        ],
    )

    return model


if __name__ == "__main__":
    model = build_model(seq_len=30, n_seq_features=7, n_beh_features=15)
    model.summary()
