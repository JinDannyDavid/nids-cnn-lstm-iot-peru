import pytest
import numpy as np
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parent.parent))

from src.evaluation.metrics import compute_fpr, full_evaluation


def test_compute_fpr_binary():
    """Verifica cálculo de FPR en clasificación binaria."""
    y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    y_pred = np.array([0, 0, 1, 1, 0, 1, 1, 1])  # FP=2, TN=2 -> FPR=0.5
    
    fpr = compute_fpr(y_true, y_pred)
    assert fpr == 0.5


def test_compute_fpr_perfect():
    """Verifica FPR con predicción perfecta."""
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0, 0, 1, 1])
    
    fpr = compute_fpr(y_true, y_pred)
    assert fpr == 0.0


def test_compute_fpr_all_false_positives():
    """Verifica FPR cuando todos los negativos son predichos como positivos."""
    y_true = np.array([0, 0, 0, 1, 1])
    y_pred = np.array([1, 1, 1, 1, 1])  # FP=3, TN=0 -> FPR=1.0
    
    fpr = compute_fpr(y_true, y_pred)
    assert fpr == 1.0


def test_compute_fpr_multiclass():
    """Verifica FPR en clasificación multiclase (promedio)."""
    y_true = np.array([0, 1, 2, 0, 1, 2])
    y_pred = np.array([0, 1, 1, 0, 2, 2])
    
    fpr = compute_fpr(y_true, y_pred)
    assert 0.0 <= fpr <= 1.0


def test_full_evaluation_binary():
    """Verifica evaluación completa en binario."""
    y_true = np.array([0, 0, 1, 1, 0, 1, 0, 1])
    y_pred = np.array([0, 0, 1, 1, 0, 1, 1, 0])
    y_prob = np.array([0.1, 0.2, 0.8, 0.9, 0.3, 0.7, 0.6, 0.4])
    
    results = full_evaluation('TestModel', y_true, y_pred, y_prob)
    
    assert 'Model' in results
    assert 'Accuracy' in results
    assert 'Precision' in results
    assert 'Recall' in results
    assert 'F1-Score' in results
    assert 'FPR' in results
    assert 'AUC-ROC' in results
    assert results['Model'] == 'TestModel'
    assert 0 <= results['Accuracy'] <= 100


def test_full_evaluation_without_probabilities():
    """Verifica evaluación sin probabilidades."""
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0, 0, 1, 1])
    
    results = full_evaluation('TestModel', y_true, y_pred, y_prob=None)
    
    assert 'AUC-ROC' in results
    assert results['AUC-ROC'] is None