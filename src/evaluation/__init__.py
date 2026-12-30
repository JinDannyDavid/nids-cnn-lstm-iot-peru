"""Módulo de evaluación y métricas."""

from src.evaluation.metrics import compute_fpr, full_evaluation
from src.evaluation.plots import plot_confusion_matrix, plot_roc_curve, plot_learning_curves
from src.evaluation.report import generate_comparison_table

__all__ = [
    "compute_fpr",
    "full_evaluation",
    "plot_confusion_matrix",
    "plot_roc_curve",
    "plot_learning_curves",
    "generate_comparison_table",
]