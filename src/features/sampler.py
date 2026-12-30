import numpy as np
from imblearn.over_sampling import SMOTE
from typing import Optional
import joblib


class SMOTESampler:
    """Wrapper para SMOTE con serialización."""

    def __init__(
        self,
        k_neighbors: int = 5,
        random_state: int = 42,
        sampling_strategy: str = "auto"
    ):
        self.k_neighbors = k_neighbors
        self.random_state = random_state
        self.sampling_strategy = sampling_strategy
        self.sampler = SMOTE(
            k_neighbors=k_neighbors,
            random_state=random_state,
            sampling_strategy=sampling_strategy
        )

    def fit_resample(self, X: np.ndarray, y: np.ndarray):
        print(f"[SMOTE] Antes: {len(X)} muestras | Distribución: {np.bincount(y)}")
        X_res, y_res = self.sampler.fit_resample(X, y)
        print(f"[SMOTE] Después: {len(X_res)} muestras | Distribución: {np.bincount(y_res)}")
        return X_res, y_res

    def save(self, path: str) -> None:
        joblib.dump(self.sampler, path)

    def load(self, path: str) -> 'SMOTESampler':
        self.sampler = joblib.load(path)
        return self