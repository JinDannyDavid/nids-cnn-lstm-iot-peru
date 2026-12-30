import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parent.parent))

from src.data.loader import load_cic_iot_diad, load_unsw_nb15


def test_load_cic_iot_diad_structure():
    """Verifica que el loader retorna un DataFrame con estructura esperada."""
    # Test con datos mock
    test_dir = Path("tests/fixtures/cic_iot_diad/flow")
    test_dir.mkdir(parents=True, exist_ok=True)
    
    # Crear CSV de prueba
    df_test = pd.DataFrame({
        'feature1': [1, 2, 3],
        'feature2': [4, 5, 6],
        'label': [0, 1, 0]
    })
    df_test.to_csv(test_dir / "test.csv", index=False)
    
    try:
        df = load_cic_iot_diad("tests/fixtures/cic_iot_diad", subset="flow")
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 3
        assert 'label' in df.columns
    finally:
        # Cleanup
        import shutil
        shutil.rmtree("tests/fixtures")


def test_load_unsw_nb15_structure():
    """Verifica que el loader de UNSW-NB15 funciona."""
    test_dir = Path("tests/fixtures/unsw_nb15")
    test_dir.mkdir(parents=True, exist_ok=True)
    
    df_train = pd.DataFrame({'feature1': [1, 2], 'label': [0, 1]})
    df_test = pd.DataFrame({'feature1': [3, 4], 'label': [0, 1]})
    df_train.to_csv(test_dir / "UNSW_NB15_training-set.csv", index=False)
    df_test.to_csv(test_dir / "UNSW_NB15_testing-set.csv", index=False)
    
    try:
        df = load_unsw_nb15("tests/fixtures/unsw_nb15")
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 4
    finally:
        import shutil
        shutil.rmtree("tests/fixtures")