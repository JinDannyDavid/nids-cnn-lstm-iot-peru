import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from typing import Tuple, Union


def stratified_split(
    X: Union[np.ndarray, pd.DataFrame],
    y: Union[np.ndarray, pd.Series],
    test_size: float = 0.15,
    val_size: float = 0.15,
    random_state: int = 42,
    stratify: bool = True
) -> Tuple:
    """
    Divide los datos en train/val/test de forma estratificada.

    Returns:
        (X_train, X_val, X_test, y_train, y_val, y_test)
    """
    stratify_param = y if stratify else None

    # Primero separar test
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify_param
    )

    # Luego separar train/val del resto
    val_size_adjusted = val_size / (1 - test_size)
    stratify_temp = y_temp if stratify else None

    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp,
        test_size=val_size_adjusted,
        random_state=random_state,
        stratify=stratify_temp
    )

    print(f"[SPLITTER] Train: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)}")
    return X_train, X_val, X_test, y_train, y_val, y_test