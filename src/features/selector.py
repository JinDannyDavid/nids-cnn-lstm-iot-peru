import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import ExtraTreesClassifier
import joblib
from typing import Optional, List


class ExtraTreeFeatureSelector:
    """
    Selección supervisada de features usando Extra Tree Classifier.
    Referencia metodológica: Farhan et al. (2025) - Scientific Reports.
    """

    def __init__(
        self,
        n_estimators: int = 200,
        n_features: int = 30,
        random_state: int = 42
    ):
        self.n_estimators = n_estimators
        self.n_features = n_features
        self.random_state = random_state
        self.model = None
        self.selected_features_ = None
        self.importances_ = None
        self.feature_names_ = None

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        feature_names: Optional[List[str]] = None
    ) -> 'ExtraTreeFeatureSelector':
        print(f"[SELECTOR] Entrenando Extra Trees con {self.n_estimators} árboles...")
        self.model = ExtraTreesClassifier(
            n_estimators=self.n_estimators,
            random_state=self.random_state,
            n_jobs=-1
        )
        self.model.fit(X_train, y_train)
        self.importances_ = self.model.feature_importances_

        # Seleccionar top-K índices por importancia
        top_k_idx = np.argsort(self.importances_)[::-1][:self.n_features]
        self.selected_features_ = sorted(top_k_idx)

        if feature_names:
            self.feature_names_ = feature_names
            selected_names = [feature_names[i] for i in self.selected_features_]
            print(f"[SELECTOR] Top {self.n_features} features: {selected_names}")

        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.selected_features_ is None:
            raise ValueError("El selector no ha sido entrenado. Llama a fit() primero.")
        return X[:, self.selected_features_]

    def fit_transform(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        feature_names: Optional[List[str]] = None
    ) -> np.ndarray:
        return self.fit(X_train, y_train, feature_names).transform(X_train)

    def plot_importances(
        self,
        feature_names: Optional[List[str]] = None,
        top_n: int = 30,
        save_path: Optional[str] = None
    ) -> None:
        if self.importances_ is None:
            raise ValueError("El selector no ha sido entrenado.")

        names = feature_names if feature_names else self.feature_names_
        if names is None:
            names = [f"feature_{i}" for i in range(len(self.importances_))]

        indices = np.argsort(self.importances_)[::-1][:top_n]
        selected_names = [names[i] for i in indices]
        values = self.importances_[indices]

        plt.figure(figsize=(12, 6))
        plt.barh(selected_names[::-1], values[::-1], color='steelblue')
        plt.xlabel('Importancia (reducción media de impureza)')
        plt.title(f'Top {top_n} Features — Extra Tree Classifier')
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150)
        plt.show()

    def save(self, path: str) -> None:
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: str) -> 'ExtraTreeFeatureSelector':
        return joblib.load(path)