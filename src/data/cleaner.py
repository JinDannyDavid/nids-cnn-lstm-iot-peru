import pandas as pd
import numpy as np
from typing import Dict, Any


class DataCleaner:
    """Pipeline de limpieza de datos para NIDS."""

    def __init__(self, label_col: str = 'label'):
        self.label_col = label_col
        self.report: Dict[str, Any] = {}

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        print(f"[CLEANER] Inicio: {df.shape}")

        # 1. Eliminar columnas completamente vacías o constantes
        df = self._drop_empty_columns(df)

        # 2. Reemplazar valores infinitos por NaN
        df = df.replace([np.inf, -np.inf], np.nan)
        self.report['inf_replaced'] = int(df.isnull().sum().sum())

        # 3. Eliminar filas con NaN
        before = len(df)
        df = df.dropna()
        self.report['rows_dropped_nan'] = before - len(df)

        # 4. Eliminar duplicados
        before = len(df)
        df = df.drop_duplicates()
        self.report['duplicates_removed'] = before - len(df)

        # 5. Eliminar features de varianza cero
        df = self._drop_zero_variance(df)

        print(f"[CLEANER] Fin: {df.shape}")
        print(f"[CLEANER] Reporte: {self.report}")
        return df

    def _drop_empty_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        all_nan = df.columns[df.isnull().all()].tolist()
        df = df.drop(columns=all_nan)
        self.report['empty_cols_dropped'] = len(all_nan)
        return df

    def _drop_zero_variance(self, df: pd.DataFrame) -> pd.DataFrame:
        numeric = df.select_dtypes(include='number')
        zero_var = numeric.columns[numeric.std() == 0].tolist()
        df = df.drop(columns=zero_var)
        self.report['zero_var_cols_dropped'] = len(zero_var)
        return df