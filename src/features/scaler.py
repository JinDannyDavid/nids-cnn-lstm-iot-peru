from sklearn.preprocessing import StandardScaler, LabelEncoder
import joblib
import numpy as np
from typing import Optional


class FeatureScaler:
    def __init__(self):
        self.scaler = StandardScaler()

    def fit_transform(self, X_train: np.ndarray) -> np.ndarray:
        return self.scaler.fit_transform(X_train)

    def transform(self, X: np.ndarray) -> np.ndarray:
        return self.scaler.transform(X)

    def save(self, path: str) -> None:
        joblib.dump(self.scaler, path)
        print(f"[SCALER] Guardado en {path}")

    def load(self, path: str) -> 'FeatureScaler':
        self.scaler = joblib.load(path)
        return self


class LabelEncoderWrapper:
    def __init__(self):
        self.encoder = LabelEncoder()
        self.classes_ = None

    def fit_transform(self, y: np.ndarray) -> np.ndarray:
        encoded = self.encoder.fit_transform(y)
        self.classes_ = self.encoder.classes_
        print(f"[ENCODER] Clases: {list(self.classes_)}")
        return encoded

    def transform(self, y: np.ndarray) -> np.ndarray:
        return self.encoder.transform(y)

    def inverse_transform(self, y_encoded: np.ndarray) -> np.ndarray:
        return self.encoder.inverse_transform(y_encoded)

    def save(self, path: str) -> None:
        joblib.dump(self.encoder, path)

    def load(self, path: str) -> 'LabelEncoderWrapper':
        self.encoder = joblib.load(path)
        self.classes_ = self.encoder.classes_
        return self