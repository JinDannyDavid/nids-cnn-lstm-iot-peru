import pandas as pd
from typing import List, Dict, Optional


def generate_comparison_table(
    results: List[Dict],
    save_path: Optional[str] = None,
    sort_by: str = 'F1-Score'
) -> pd.DataFrame:
    """
    Genera la tabla comparativa de modelos lista para el paper.

    Args:
        results: Lista de dicts con métricas por modelo
        save_path: Ruta para guardar el CSV
        sort_by: Columna por la que ordenar (default: F1-Score)
    """
    df = pd.DataFrame(results)
    df = df.sort_values(sort_by, ascending=False)
    df = df.round(2)

    # Highlight del mejor modelo
    print("\n📊 TABLA COMPARATIVA FINAL")
    print("=" * 80)
    print(df.to_string(index=False))
    print("=" * 80)

    if save_path:
        df.to_csv(save_path, index=False)
        print(f"\n[OK] Tabla guardada en {save_path}")

    return df