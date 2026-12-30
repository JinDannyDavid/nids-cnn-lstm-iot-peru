# Documentación Técnica de la Arquitectura

## Visión General

El sistema NIDS-CNN-LSTM-IoT-Peru implementa un modelo híbrido de Deep Learning
para detección de intrusiones en redes IoT, combinando capas convolucionales (CNN)
para extracción de características espaciales y capas recurrentes (LSTM) para
captura de dependencias temporales.

## Pipeline de Procesamiento

```
CIC IoT-DIAD 2024 (84 features)
    → Limpieza (NaN, inf, duplicados)
    → Label Encoding
    → StandardScaler
    → Extra Tree Classifier (top-30 features)
    → SMOTE (balanceo de clases)
    → Train / Val / Test split (70/15/15)
    → CNN-LSTM Híbrido
    → Clasificación Binaria + Multiclase (8 clases)
    → Evaluación: Accuracy, F1, Recall, FPR, AUC-ROC
    → Validación cruzada: UNSW-NB15
```

## Arquitectura del Modelo CNN-LSTM

### Bloque CNN (Extracción Espacial)
```
Input (30 features, 1)
    │
Conv1D(64 filtros, kernel=3, ReLU) + BatchNorm + MaxPooling1D(2) + Dropout(0.3)
    │
Conv1D(128 filtros, kernel=3, ReLU) + BatchNorm + MaxPooling1D(2) + Dropout(0.3)
```

### Bloque LSTM (Captura Temporal)
```
LSTM(128 unidades, return_sequences=True) + Dropout(0.3)
    │
LSTM(64 unidades, return_sequences=False) + Dropout(0.3)
```

### Cabeza de Clasificación
```
Dense(64, ReLU) + Dropout(0.3)
    │
├── Dense(1, Sigmoid)     → Clasificación Binaria
└── Dense(8, Softmax)     → Clasificación Multiclase
```

### Hiperparámetros Clave
| Parámetro | Valor |
|---|---|
| Optimizador | Adam (lr=0.001) |
| Loss Binario | Binary Crossentropy |
| Loss Multiclase | Sparse Categorical Crossentropy |
| L2 Regularization | 0.001 |
| Batch Size | 32 |
| Épocas máximas | 100 |
| Early Stopping | Paciencia 10 |
| Reduce LR | Factor 0.1, Paciencia 5 |

## Modelos Baseline

1. **Random Forest**: 200 árboles, max_depth=15
2. **XGBoost**: 200 estimadores, max_depth=6, learning_rate=0.1
3. **DNN**: 3 capas Dense (256, 128, 64) + Dropout(0.3)
4. **CNN Solo**: 2 Conv1D + MaxPooling + Dense (sin LSTM)
5. **LSTM Solo**: 2 LSTM (128, 64) + Dense (sin CNN)

## Datasets

### CIC IoT-DIAD 2024 (Entrenamiento)
- Registros: ~414,990
- Features: 84 (flow-based)
- Clases: 33 tipos de ataque (7 categorías)
- Fuente: UNB CIC

### UNSW-NB15 (Validación Cruzada)
- Registros: 257,673
- Features: 43
- Clases: 9 tipos de ataque
- Fuente: UNSW Research

## Métricas de Evaluación

- **Accuracy**: (TP + TN) / Total
- **Precision**: TP / (TP + FP)
- **Recall**: TP / (TP + FN)
- **F1-Score**: 2 * (Precision * Recall) / (Precision + Recall)
- **FPR**: FP / (FP + TN) — Métrica crítica para NIDS
- **AUC-ROC**: Area Under the ROC Curve

## Reproducibilidad

- Semilla global: 42 (Python, NumPy, TensorFlow)
- Configuración centralizada: `config.yaml`
- Versiones fijas: `requirements.txt`
- MLflow para tracking de experimentos