import tensorflow as tf
from tensorflow.keras import layers, models, regularizers
from tensorflow.keras.callbacks import (
    EarlyStopping, ModelCheckpoint, ReduceLROnPlateau, TensorBoard
)
from typing import List


def build_cnn_lstm(
    n_features: int,
    n_classes: int = 1,
    conv_filters_1: int = 64,
    conv_filters_2: int = 128,
    kernel_size: int = 3,
    pool_size: int = 2,
    lstm_units_1: int = 128,
    lstm_units_2: int = 64,
    dropout_rate: float = 0.3,
    dense_units: int = 64,
    l2_reg: float = 0.001,
    learning_rate: float = 0.001,
) -> tf.keras.Model:
    """
    Arquitectura CNN-LSTM híbrida para NIDS-IoT.

    Flujo:
        Input → Conv1D × 2 + MaxPooling + Dropout
              → LSTM × 2 + Dropout
              → Dense + Dropout
              → Output (Sigmoid | Softmax)
    """

    # Reshape requerido: (batch, features) → (batch, features, 1)
    inputs = layers.Input(shape=(n_features, 1), name='input')

    # ── BLOQUE CNN ──────────────────────────────────────────────────
    x = layers.Conv1D(
        filters=conv_filters_1, kernel_size=kernel_size,
        activation='relu', padding='same',
        kernel_regularizer=regularizers.l2(l2_reg),
        name='conv1d_1'
    )(inputs)
    x = layers.BatchNormalization(name='bn_1')(x)
    x = layers.MaxPooling1D(pool_size=pool_size, name='pool_1')(x)
    x = layers.Dropout(dropout_rate, name='drop_conv_1')(x)

    x = layers.Conv1D(
        filters=conv_filters_2, kernel_size=kernel_size,
        activation='relu', padding='same',
        kernel_regularizer=regularizers.l2(l2_reg),
        name='conv1d_2'
    )(x)
    x = layers.BatchNormalization(name='bn_2')(x)
    x = layers.MaxPooling1D(pool_size=pool_size, name='pool_2')(x)
    x = layers.Dropout(dropout_rate, name='drop_conv_2')(x)

    # ── BLOQUE LSTM ──────────────────────────────────────────────────
    x = layers.LSTM(
        lstm_units_1, return_sequences=True,
        kernel_regularizer=regularizers.l2(l2_reg),
        name='lstm_1'
    )(x)
    x = layers.Dropout(dropout_rate, name='drop_lstm_1')(x)

    x = layers.LSTM(
        lstm_units_2, return_sequences=False,
        kernel_regularizer=regularizers.l2(l2_reg),
        name='lstm_2'
    )(x)
    x = layers.Dropout(dropout_rate, name='drop_lstm_2')(x)

    # ── CLASIFICACIÓN ────────────────────────────────────────────────
    x = layers.Dense(
        dense_units, activation='relu',
        kernel_regularizer=regularizers.l2(l2_reg),
        name='dense_1'
    )(x)

    if n_classes == 1:
        outputs = layers.Dense(1, activation='sigmoid', name='output_binary')(x)
        loss = 'binary_crossentropy'
        metrics = ['accuracy']
    else:
        outputs = layers.Dense(n_classes, activation='softmax', name='output_multiclass')(x)
        loss = 'sparse_categorical_crossentropy'
        metrics = ['accuracy']

    model = models.Model(inputs=inputs, outputs=outputs, name='CNN_LSTM_NIDS')
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss=loss,
        metrics=metrics
    )
    return model


def get_callbacks(
    model_path: str,
    log_dir: str,
    patience: int = 10
) -> List[tf.keras.callbacks.Callback]:
    return [
        EarlyStopping(
            monitor='val_loss', patience=patience,
            restore_best_weights=True, verbose=1
        ),
        ModelCheckpoint(
            filepath=model_path, monitor='val_loss',
            save_best_only=True, verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_loss', factor=0.1,
            patience=5, min_lr=1e-6, verbose=1
        ),
        TensorBoard(log_dir=log_dir, histogram_freq=1),
    ]