import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parent.parent))

from src.data.cleaner import DataCleaner
from src.data.splitter import stratified_split
from src.features.scaler import FeatureScaler, LabelEncoderWrapper


def test_data_cleaner_removes_nan():
    """Verifica que el cleaner elimina filas con NaN."""
    df = pd.DataFrame({
        'a': [1, 2, np.nan, 4],
        'b': [5, np.nan, 7, 8],
        'label': [0, 1, 0, 1]
    })
    cleaner = DataCleaner(label_col='label')
    df_clean = cleaner.fit_transform(df)
    assert df_clean.isnull().sum().sum() == 0
    assert len(df_clean) == 2  # Solo 2 filas sin NaN


def test_data_cleaner_removes_inf():
    """Verifica que el cleaner reemplaza infinitos por NaN y los elimina."""
    df = pd.DataFrame({
        'a': [1, 2, np.inf, 4],
        'b': [5, -np.inf, 7, 8],
        'label': [0, 1, 0, 1]
    })
    cleaner = DataCleaner(label_col='label')
    df_clean = cleaner.fit_transform(df)
    assert len(df_clean) == 2


def test_data_cleaner_removes_duplicates():
    """Verifica que el cleaner elimina duplicados."""
    df = pd.DataFrame({
        'a': [1, 2, 2, 3],
        'b': [4, 5, 5, 6],
        'label': [0, 1, 1, 0]
    })
    cleaner = DataCleaner(label_col='label')
    df_clean = cleaner.fit_transform(df)
    assert len(df_clean) == 3


def test_stratified_split_proportions():
    """Verifica que la división estratificada mantiene proporciones."""
    X = np.random.rand(100, 10)
    y = np.array([0]*70 + [1]*30)  # 70/30 split
    
    X_train, X_val, X_test, y_train, y_val, y_test = stratified_split(
        X, y, test_size=0.2, val_size=0.2, random_state=42
    )
    
    # Verificar proporciones aproximadas
    assert len(X_train) == 60
    assert len(X_val) == 20
    assert len(X_test) == 20
    
    # Verificar estratificación en test
    test_ratio = np.mean(y_test)
    assert abs(test_ratio - 0.3) < 0.1


def test_feature_scaler_fit_transform():
    """Verifica que el scaler funciona correctamente."""
    X_train = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    X_test = np.array([[2.0, 3.0], [4.0, 5.0]])
    
    scaler = FeatureScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Media ~0, std ~1 en train
    assert abs(X_train_scaled.mean()) < 1e-10
    assert abs(X_train_scaled.std() - 1.0) < 1e-10


def test_label_encoder_wrapper():
    """Verifica que el encoder funciona correctamente."""
    y = np.array(['normal', 'attack', 'normal', 'dos'])
    
    encoder = LabelEncoderWrapper()
    y_encoded = encoder.fit_transform(y)
    
    assert len(encoder.classes_) == 3
    assert set(encoder.classes_) == {'normal', 'attack', 'dos'}
    
    # Inverse transform
    y_decoded = encoder.inverse_transform(y_encoded)
    assert np.array_equal(y, y_decoded)