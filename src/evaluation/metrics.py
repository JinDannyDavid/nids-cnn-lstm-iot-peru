import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix,
    classification_report
)
from typing import Optional, Dict


def compute_fpr(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """False Positive Rate = FP / (FP + TN)"""
    cm = confusion_matrix(y_true, y_pred)
    if cm.shape == (2, 2):
        tn, fp, fn, tp = cm.ravel()
        return fp / (fp + tn) if (fp + tn) > 0 else 0.0
    # Para multiclase: promedio de FPR por clase
    fpr_per_class = []
    for i in range(cm.shape[0]):
        fp = cm[:, i].sum() - cm[i, i]
        tn = cm.sum() - cm[i, :].sum() - cm[:, i].sum() + cm[i, i]
        fpr_per_class.append(fp / (fp + tn) if (fp + tn) > 0 else 0.0)
    return np.mean(fpr_per_class)


def full_evaluation(
    model_name: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: Optional[np.ndarray] = None
) -> Dict[str, float]:
    """Evaluación completa de un modelo."""
    results = {
        'Model': model_name,
        'Accuracy': round(accuracy_score(y_true, y_pred) * 100, 2),
        'Precision': round(precision_score(y_true, y_pred, average='weighted', zero_division=0) * 100, 2),
        'Recall': round(recall_score(y_true, y_pred, average='weighted', zero_division=0) * 100, 2),
        'F1-Score': round(f1_score(y_true, y_pred, average='weighted', zero_division=0) * 100, 2),
        'FPR': round(compute_fpr(y_true, y_pred) * 100, 4),
    }
    if y_prob is not None:
        try:
            results['AUC-ROC'] = round(
                roc_auc_score(y_true, y_prob, multi_class='ovr', average='weighted'), 4
            )
        except Exception:
            results['AUC-ROC'] = None
    return results