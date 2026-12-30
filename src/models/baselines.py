from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier
import tensorflow as tf


BASELINES = {

    'Random Forest': RandomForestClassifier(
        n_estimators=200, max_depth=15,
        random_state=42, n_jobs=-1
    ),

    'XGBoost': XGBClassifier(
        n_estimators=200, max_depth=6,
        learning_rate=0.1, use_label_encoder=False,
        eval_metric='logloss', random_state=42,
        tree_method='hist', device='cuda'
    ),

    'DNN': None,

    'CNN solo': None,

    'LSTM solo': None,
}


def build_dnn(n_features: int, n_classes: int = 1):
    """Baseline DNN: 3 capas Dense + ReLU + Dropout."""
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(n_features,)),
        tf.keras.layers.Dense(256, activation='relu'),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(128, activation='relu'),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(64, activation='relu'),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(
            1 if n_classes == 1 else n_classes,
            activation='sigmoid' if n_classes == 1 else 'softmax'
        ),
    ], name='DNN_baseline')
    model.compile(
        optimizer='adam',
        loss='binary_crossentropy' if n_classes == 1 else 'sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    return model


def build_cnn_only(n_features: int, n_classes: int = 1):
    """Baseline CNN 1D sin LSTM."""
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(n_features, 1)),
        tf.keras.layers.Conv1D(64, 3, activation='relu', padding='same'),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.MaxPooling1D(2),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Conv1D(128, 3, activation='relu', padding='same'),
        tf.keras.layers.MaxPooling1D(2),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(64, activation='relu'),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(
            1 if n_classes == 1 else n_classes,
            activation='sigmoid' if n_classes == 1 else 'softmax'
        ),
    ], name='CNN_only_baseline')
    model.compile(
        optimizer='adam',
        loss='binary_crossentropy' if n_classes == 1 else 'sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    return model


def build_lstm_only(n_features: int, n_classes: int = 1):
    """Baseline LSTM sin CNN."""
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(n_features, 1)),
        tf.keras.layers.LSTM(128, return_sequences=True),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.LSTM(64, return_sequences=False),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(64, activation='relu'),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(
            1 if n_classes == 1 else n_classes,
            activation='sigmoid' if n_classes == 1 else 'softmax'
        ),
    ], name='LSTM_only_baseline')
    model.compile(
        optimizer='adam',
        loss='binary_crossentropy' if n_classes == 1 else 'sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    return model