import pandas as pd
from pathlib import Path
from typing import Optional


def load_cic_iot_diad(data_dir: str, subset: str = "flow") -> pd.DataFrame:
    """
    Carga el dataset CIC IoT-DIAD 2024.

    Args:
        data_dir: Ruta al directorio con los CSV del dataset
        subset: "flow" (anomaly detection) | "packet" (device identification)

    Returns:
        DataFrame con todos los CSV concatenados
    """
    path = Path(data_dir) / subset
    csv_files = list(path.glob("*.csv"))

    if not csv_files:
        raise FileNotFoundError(f"No se encontraron CSV en {path}")

    dfs = []
    for f in csv_files:
        df = pd.read_csv(f, low_memory=False)
        dfs.append(df)
        print(f"  Cargado: {f.name} → {len(df):,} registros")

    df_total = pd.concat(dfs, ignore_index=True)
    print(f"\n[OK] Total: {len(df_total):,} registros · {df_total.shape[1]} features")
    return df_total


def load_unsw_nb15(data_dir: str) -> pd.DataFrame:
    """Carga el dataset UNSW-NB15 (train + test combinados)."""
    path = Path(data_dir)
    train = pd.read_csv(path / "UNSW_NB15_training-set.csv")
    test = pd.read_csv(path / "UNSW_NB15_testing-set.csv")
    df = pd.concat([train, test], ignore_index=True)
    print(f"[OK] UNSW-NB15: {len(df):,} registros · {df.shape[1]} features")
    return df