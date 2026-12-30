import pytest
import numpy as np
import tensorflow as tf
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parent.parent))

from src.models.cnn_lstm import build_cnn_lstm
from src.models.baselines import build_dnn, build_cnn_only, build_lstm_only


def test_build_cnn_lstm_binary():
    """Verifica que el modelo CNN-LSTM binario se construye correctamente."""
    model = build_cnn_lstm(n_features=30, n_classes=1)
    
    assert isinstance(model, tf.keras.Model)
    assert model.input_shape == (None, 30, 1)
    assert model.output_shape == (None, 1)
    assert model.name == 'CNN_LSTM_NIDS'
    
    # Verificar compilación
    assert model.optimizer is not None
    assert model.loss == 'binary_crossentropy'


def test_build_cnn_lstm_multiclass():
    """Verifica que el modelo CNN-LSTM multiclase se construye correctamente."""
    model = build_cnn_lstm(n_features=30, n_classes=8)
    
    assert model.output_shape == (None, 8)
    assert model.loss == 'sparse_categorical_crossentropy'


def test_cnn_lstm_forward_pass():
    """Verifica forward pass del modelo."""
    model = build_cnn_lstm(n_features=30, n_classes=1)
    X = np.random.rand(4, 30, 1).astype(np.float32)
    
    preds = model.predict(X, verbose=0)
    
    assert preds.shape == (4, 1)
    assert np.all(preds >= 0) and np.all(preds <= 1)  # Sigmoid output


def test_build_dnn():
    """Verifica que el baseline DNN se construye correctamente."""
    model = build_dnn(n_features=30, n_classes=1)
    
    assert isinstance(model, tf.keras.Sequential)
    assert model.input_shape == (None, 30)
    assert model.output_shape == (None, 1)


def test_build_cnn_only():
    """Verifica que el baseline CNN solo se construye correctamente."""
    model = build_cnn_only(n_features=30, n_classes=1)
    
    assert isinstance(model, tf.keras.Sequential)
    assert model.input_shape == (None, 30, 1)
    assert model.output_shape == (None, 1)


def test_build_lstm_only():
    """Verifica que el baseline LSTM solo se construye correctamente."""
    model = build_lstm_only(n_features=30, n_classes=1)
    
    assert isinstance(model, tf.keras.Sequential)
    assert model.input_shape == (None, 30, 1)
    assert model.output_shape == (None, 1)