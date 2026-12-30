# 🛡️ NIDS-CNN-LSTM-IoT-Peru

> **Sistema de Detección de Intrusiones en Redes IoT mediante Modelo Híbrido CNN-LSTM con Reducción de Falsos Positivos**
>
> Tesis de Pregrado · Ingeniería de Sistemas · Universidad Continental · Huancayo, Perú · 2025–2026

[![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python)](https://python.org)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.15-orange?logo=tensorflow)](https://tensorflow.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.35-red?logo=streamlit)](https://streamlit.io)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)
[![Status](https://img.shields.io/badge/Status-En%20Desarrollo-yellow)]()

---

## 📋 Tabla de Contenidos

- [Descripción General](#descripción-general)
- [Arquitectura del Sistema](#arquitectura-del-sistema)
- [Stack Tecnológico](#stack-tecnológico)
- [Estructura del Repositorio](#estructura-del-repositorio)
- [Fases de Desarrollo](#fases-de-desarrollo)
  - [Fase 0 · Configuración del Entorno](#fase-0--configuración-del-entorno-y-repositorio)
  - [Fase 1 · Adquisición y Exploración de Datos](#fase-1--adquisición-y-exploración-de-datos)
  - [Fase 2 · Preprocesamiento del Pipeline](#fase-2--preprocesamiento-del-pipeline)
  - [Fase 3 · Selección de Features](#fase-3--selección-de-features-con-extra-tree-classifier)
  - [Fase 4 · Diseño y Entrenamiento del Modelo CNN-LSTM](#fase-4--diseño-y-entrenamiento-del-modelo-cnn-lstm)
  - [Fase 5 · Modelos Baseline para Comparación](#fase-5--entrenamiento-de-modelos-baseline)
  - [Fase 6 · Evaluación y Métricas](#fase-6--evaluación-comparativa-y-métricas)
  - [Fase 7 · Prototipo Streamlit](#fase-7--prototipo-funcional-dashboard-streamlit)
  - [Fase 8 · Validación Cruzada](#fase-8--validación-cruzada-unsw-nb15)
  - [Fase 9 · Documentación y Publicación](#fase-9--documentación-y-preparación-para-publicación)
- [Instalación](#instalación)
- [Uso Rápido](#uso-rápido)
- [Datasets](#datasets)
- [Resultados Esperados](#resultados-esperados)
- [Contribución](#contribución)
- [Referencias](#referencias)

---

## Descripción General

Este repositorio contiene el código fuente, notebooks de experimentación y prototipo de despliegue del sistema NIDS (Network-based Intrusion Detection System) propuesto como eje tecnológico de la tesis de pregrado en Ingeniería de Sistemas.

### Problema que resuelve

Los sistemas IDS basados en firmas (Snort, Suricata) son incapaces de detectar ataques zero-day en redes IoT. Los modelos de deep learning existentes presentan:

- **FPR elevado** (hasta 9.17% en la literatura reciente, Gueriani et al., 2024)
- **Desbalance de clases no corregido** → recall bajo en ataques minoritarios (XSS: 0.8%, BruteForce: 0.03%)
- **Uso de datasets obsoletos** (CICIDS2017, NSL-KDD) no representativos de amenazas IoT actuales

### Solución propuesta

Modelo híbrido **CNN-LSTM** con pipeline de preprocesamiento optimizado:

```
CIC IoT-DIAD 2024 (84 features) 
    → Limpieza + StandardScaler 
    → Extra Tree Classifier (feature selection supervisada) 
    → SMOTE (balanceo de clases) 
    → CNN (extracción espacial) + LSTM (dependencias temporales) 
    → Clasificación Binaria + Multiclase (8 clases)
    → Evaluación: Accuracy, F1, Recall, FPR
    → Validación cruzada: UNSW-NB15
    → Dashboard Streamlit
```

### Hipótesis de investigación

> Un modelo híbrido CNN-LSTM con Extra Tree Classifier y SMOTE, entrenado sobre el dataset CIC IoT-DIAD 2024, logrará una tasa de falsos positivos (FPR) inferior al 5% y una accuracy superior al 99% en clasificación binaria, superando el rendimiento de los modelos individuales CNN, LSTM, DNN, Random Forest y XGBoost evaluados sobre el mismo dataset.

---

## Arquitectura del Sistema

```
┌─────────────────────────────────────────────────────────────────────┐
│                        SISTEMA NIDS-CNN-LSTM                        │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│  ┌──────────────────┐    ┌───────────────────────────────────────┐  │
│  │   CAPA DE DATOS   │    │         CAPA DE PREPROCESO            │  │
│  │                  │    │                                       │  │
│  │  CIC IoT-DIAD    │───▶│  1. Limpieza (NaN, inf, duplicados)  │  │
│  │  2024 (84 feat.) │    │  2. Label Encoding                   │  │
│  │                  │    │  3. StandardScaler                    │  │
│  │  UNSW-NB15       │    │  4. Extra Tree Classifier (top-K)    │  │
│  │  (validación)    │    │  5. SMOTE (oversampling)             │  │
│  └──────────────────┘    │  6. Train / Val / Test split 70/15/15│  │
│                          └──────────────────┬────────────────────┘  │
│                                             │                       │
│  ┌──────────────────────────────────────────▼────────────────────┐  │
│  │                    CAPA DE MODELO CNN-LSTM                     │  │
│  │                                                               │  │
│  │   Input (K features, 1)                                       │  │
│  │       │                                                       │  │
│  │   ┌───▼───────────────────────────────┐                       │  │
│  │   │  Conv1D (64 filtros, kernel=3)    │  ← Extracción         │  │
│  │   │  BatchNormalization               │    espacial           │  │
│  │   │  MaxPooling1D                     │                       │  │
│  │   │  Dropout (0.3)                    │                       │  │
│  │   │  Conv1D (128 filtros, kernel=3)   │                       │  │
│  │   │  MaxPooling1D                     │                       │  │
│  │   └───────────────────────────────────┘                       │  │
│  │       │                                                       │  │
│  │   ┌───▼───────────────────────────────┐                       │  │
│  │   │  LSTM (128 units, return_seq=True)│  ← Captura            │  │
│  │   │  Dropout (0.3)                    │    temporal           │  │
│  │   │  LSTM (64 units, return_seq=False)│                       │  │
│  │   │  Dropout (0.3)                    │                       │  │
│  │   └───────────────────────────────────┘                       │  │
│  │       │                                                       │  │
│  │   ┌───▼───────────────────────────────┐                       │  │
│  │   │  Dense (64, ReLU)                 │  ← Clasificación      │  │
│  │   │  Dense (1, Sigmoid)  [Binario]    │                       │  │
│  │   │  Dense (8, Softmax)  [Multiclase] │                       │  │
│  │   └───────────────────────────────────┘                       │  │
│  └───────────────────────────────────────────────────────────────┘  │
│                                                                     │
│  ┌──────────────────────────────────────────────────────────────┐   │
│  │                   CAPA DE EVALUACIÓN                          │   │
│  │  Accuracy · Precision · Recall · F1-Score · FPR · AUC-ROC   │   │
│  │  Confusion Matrix · Classification Report · Learning Curves  │   │
│  └──────────────────────────────────────────────────────────────┘   │
│                                                                     │
│  ┌──────────────────────────────────────────────────────────────┐   │
│  │               CAPA DE DESPLIEGUE · Streamlit                  │   │
│  │   Upload CSV → Preproceso → Inferencia → Visualización        │   │
│  └──────────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────────┘
```

---

## Stack Tecnológico

### Lenguaje y entorno base

| Tecnología | Versión | Rol |
|---|---|---|
| Python | 3.11 | Lenguaje principal del proyecto |
| Google Colab | Pro | Entrenamiento con GPU T4/A100 (gratis) |
| Jupyter Notebook | 7.x | Experimentación y documentación de código |
| Git + GitHub | Latest | Control de versiones y repositorio público |

### Deep Learning y Machine Learning

| Librería | Versión | Rol |
|---|---|---|
| TensorFlow | 2.15 | Backend de entrenamiento del modelo CNN-LSTM |
| Keras | Integrado en TF | API de alto nivel para construcción de capas |
| Scikit-learn | 1.5 | Preprocesamiento, métricas, modelos baseline |
| imbalanced-learn | 0.12 | SMOTE y técnicas de resampling |
| XGBoost | 2.1 | Modelo baseline de comparación |

### Procesamiento de datos

| Librería | Versión | Rol |
|---|---|---|
| Pandas | 2.2 | Carga, limpieza y exploración de datasets |
| NumPy | 1.26 | Operaciones matriciales y tensores |
| SciPy | 1.13 | Estadística descriptiva del análisis |

### Visualización y análisis

| Librería | Versión | Rol |
|---|---|---|
| Matplotlib | 3.9 | Curvas de aprendizaje, ROC, confusion matrix |
| Seaborn | 0.13 | Heatmaps, distribuciones, correlaciones |
| Plotly | 5.x | Gráficas interactivas en el dashboard |

### Prototipo y despliegue

| Tecnología | Versión | Rol |
|---|---|---|
| Streamlit | 1.35 | Dashboard web del prototipo NIDS |
| MLflow | 2.x | Registro de experimentos y métricas |

### Gestión de experimentos y reproducibilidad

| Herramienta | Uso |
|---|---|
| `requirements.txt` | Dependencias exactas del proyecto |
| `config.yaml` | Hiperparámetros centralizados |
| `seeds` globales | Reproducibilidad: `np.random.seed(42)`, `tf.random.set_seed(42)` |
| `.env` | Variables de entorno (rutas de datasets) |

---

## Estructura del Repositorio

```
nids-cnn-lstm-iot-peru/
│
├── 📁 data/
│   ├── raw/                    # Datasets originales (no versionados en Git)
│   │   ├── cic_iot_diad_2024/  # Subdirectorios flow-based y packet-based
│   │   └── unsw_nb15/          # UNSW-NB15 CSV files
│   ├── processed/              # Datos ya limpios y preprocesados
│   └── splits/                 # Train / val / test splits serializados
│
├── 📁 notebooks/
│   ├── 01_exploratory_analysis.ipynb   # Fase 1: EDA completo
│   ├── 02_preprocessing.ipynb          # Fase 2: Pipeline de preproceso
│   ├── 03_feature_selection.ipynb      # Fase 3: Extra Tree Classifier
│   ├── 04_model_cnn_lstm.ipynb         # Fase 4: Diseño y entrenamiento
│   ├── 05_baselines.ipynb              # Fase 5: RF, XGBoost, DNN, LSTM solo
│   ├── 06_evaluation.ipynb             # Fase 6: Métricas y comparación
│   └── 07_crossval_unswnb15.ipynb      # Fase 8: Validación cruzada
│
├── 📁 src/
│   ├── __init__.py
│   ├── data/
│   │   ├── loader.py           # Carga de datasets con validación
│   │   ├── cleaner.py          # Limpieza: NaN, inf, duplicados
│   │   └── splitter.py         # División estratificada train/val/test
│   ├── features/
│   │   ├── scaler.py           # StandardScaler wrapper
│   │   ├── encoder.py          # LabelEncoder para etiquetas
│   │   ├── selector.py         # Extra Tree Classifier feature selection
│   │   └── sampler.py          # SMOTE pipeline wrapper
│   ├── models/
│   │   ├── cnn_lstm.py         # Arquitectura CNN-LSTM principal
│   │   ├── baselines.py        # DNN, CNN solo, LSTM solo, RF, XGBoost
│   │   └── callbacks.py        # EarlyStopping, ModelCheckpoint, ReduceLR
│   ├── evaluation/
│   │   ├── metrics.py          # Accuracy, F1, Recall, FPR, AUC-ROC
│   │   ├── plots.py            # Confusion matrix, ROC curve, learning curves
│   │   └── report.py           # Generador de tabla comparativa
│   └── utils/
│       ├── config.py           # Carga de config.yaml
│       ├── logger.py           # Logging estructurado
│       └── seed.py             # Semilla global de reproducibilidad
│
├── 📁 dashboard/
│   ├── app.py                  # App principal de Streamlit
│   ├── pages/
│   │   ├── 1_prediccion.py     # Subida CSV → predicción en tiempo real
│   │   ├── 2_metricas.py       # Visualización de métricas del modelo
│   │   └── 3_comparacion.py    # Tabla comparativa de modelos
│   └── assets/
│       ├── model/              # Modelo exportado (.h5 / SavedModel)
│       ├── scaler.pkl          # StandardScaler serializado
│       └── selector.pkl        # Feature selector serializado
│
├── 📁 experiments/
│   ├── mlflow/                 # Runs de MLflow
│   └── logs/                   # TensorBoard logs
│
├── 📁 tests/
│   ├── test_loader.py
│   ├── test_preprocessor.py
│   ├── test_model.py
│   └── test_metrics.py
│
├── 📁 docs/
│   ├── arquitectura.md         # Documentación técnica de la arquitectura
│   ├── datasets.md             # Descripción detallada de los datasets
│   └── resultados.md           # Resultados experimentales finales
│
├── config.yaml                 # Hiperparámetros y configuración global
├── requirements.txt            # Dependencias exactas del proyecto
├── requirements-dev.txt        # Dependencias de desarrollo (pytest, etc.)
├── .env.example                # Plantilla de variables de entorno
├── .gitignore                  # Exclusiones (datos crudos, modelos grandes, .env)
├── Makefile                    # Comandos de automatización del proyecto
└── README.md                   # Este archivo
```

---

## Fases de Desarrollo

---

### Fase 0 · Configuración del Entorno y Repositorio

**Objetivo:** Establecer el entorno de trabajo reproducible desde cero antes de escribir una sola línea de código de modelo.

**Duración estimada:** 3–5 días

#### 0.1 Inicializar el repositorio Git

```bash
# Crear repositorio en GitHub (público para citar en la tesis)
git init nids-cnn-lstm-iot-peru
cd nids-cnn-lstm-iot-peru
git remote add origin https://github.com/<usuario>/nids-cnn-lstm-iot-peru.git

# Crear estructura de directorios
mkdir -p data/{raw,processed,splits}
mkdir -p notebooks src/{data,features,models,evaluation,utils}
mkdir -p dashboard/{pages,assets/{model}}
mkdir -p experiments/{mlflow,logs} tests docs
touch .gitignore .env.example config.yaml requirements.txt Makefile
```

#### 0.2 Configurar `.gitignore`

```gitignore
# Datos crudos (demasiado grandes para Git)
data/raw/
data/processed/
data/splits/

# Modelos entrenados pesados
dashboard/assets/model/

# Entornos y secretos
.env
__pycache__/
*.pyc
.ipynb_checkpoints/
experiments/mlflow/
*.h5
*.pkl

# Artefactos de sistema
.DS_Store
Thumbs.db
```

#### 0.3 Archivo `config.yaml` (fuente única de verdad para hiperparámetros)

```yaml
# ============================================================
# CONFIGURACIÓN GLOBAL — NIDS-CNN-LSTM-IoT-Peru
# ============================================================

seed: 42

# Rutas de datos
paths:
  data_raw_cic:    "data/raw/cic_iot_diad_2024/"
  data_raw_unsw:   "data/raw/unsw_nb15/"
  data_processed:  "data/processed/"
  splits:          "data/splits/"
  model_output:    "dashboard/assets/model/"
  logs:            "experiments/logs/"

# Preprocesamiento
preprocessing:
  test_size:       0.15
  val_size:        0.15
  stratify:        true
  scaler:          "StandardScaler"       # StandardScaler | MinMaxScaler
  encode_labels:   true

# Selección de features
feature_selection:
  method:          "ExtraTreesClassifier"
  n_estimators:    200
  n_features:      30                     # Top-K features a retener
  random_state:    42

# SMOTE
smote:
  k_neighbors:     5
  random_state:    42
  sampling_strategy: "auto"

# Arquitectura CNN-LSTM
model:
  conv_filters_1:  64
  conv_filters_2:  128
  kernel_size:     3
  pool_size:       2
  lstm_units_1:    128
  lstm_units_2:    64
  dropout_rate:    0.3
  dense_units:     64
  activation_hidden: "relu"
  activation_output_binary:     "sigmoid"
  activation_output_multiclass: "softmax"
  l2_reg:          0.001

# Entrenamiento
training:
  epochs:          100
  batch_size:      32
  learning_rate:   0.001
  optimizer:       "Adam"
  loss_binary:     "binary_crossentropy"
  loss_multiclass: "sparse_categorical_crossentropy"
  patience_early_stop: 10
  patience_reduce_lr:  5
  factor_reduce_lr:    0.1
  min_lr:          0.00001

# Evaluación
evaluation:
  threshold:       0.5                    # Umbral de decisión binaria
  metrics:         ["accuracy", "f1", "recall", "precision", "fpr", "auc"]
  cv_folds:        5
```

#### 0.4 Instalar dependencias

```bash
# Crear y activar entorno virtual
python -m venv .venv
source .venv/bin/activate        # Linux/Mac
# .venv\Scripts\activate         # Windows

# Instalar dependencias de producción
pip install -r requirements.txt

# Instalar dependencias de desarrollo
pip install -r requirements-dev.txt
```

**`requirements.txt`:**

```text
# Core ML/DL
tensorflow==2.15.0
scikit-learn==1.5.0
imbalanced-learn==0.12.3
xgboost==2.1.1

# Data processing
pandas==2.2.2
numpy==1.26.4
scipy==1.13.1

# Visualization
matplotlib==3.9.0
seaborn==0.13.2
plotly==5.22.0

# Dashboard
streamlit==1.35.0

# Experiment tracking
mlflow==2.13.0

# Utilities
pyyaml==6.0.1
python-dotenv==1.0.1
joblib==1.4.2
```

**`requirements-dev.txt`:**

```text
pytest==8.2.0
pytest-cov==5.0.0
black==24.4.2
flake8==7.0.0
jupyter==1.0.0
ipykernel==6.29.4
```

#### 0.5 Configurar semilla global de reproducibilidad

```python
# src/utils/seed.py
import os
import random
import numpy as np
import tensorflow as tf

def set_global_seed(seed: int = 42) -> None:
    """Garantiza reproducibilidad completa en todos los componentes."""
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    print(f"[SEED] Semilla global fijada: {seed}")
```

#### 0.6 Makefile para automatización

```makefile
.PHONY: setup test lint clean dashboard

setup:
	pip install -r requirements.txt -r requirements-dev.txt

test:
	pytest tests/ --cov=src --cov-report=term-missing -v

lint:
	black src/ dashboard/ tests/
	flake8 src/ dashboard/ tests/ --max-line-length=100

clean:
	find . -type d -name __pycache__ -exec rm -rf {} +
	find . -name "*.pyc" -delete

dashboard:
	streamlit run dashboard/app.py --server.port 8501

notebook:
	jupyter notebook notebooks/

mlflow:
	mlflow ui --port 5000
```

---

### Fase 1 · Adquisición y Exploración de Datos

**Objetivo:** Descargar los datasets, entender su estructura, distribución de clases y calidad antes de cualquier transformación.

**Duración estimada:** 1–2 semanas

**Notebook:** `notebooks/01_exploratory_analysis.ipynb`

#### 1.1 Descarga de datasets

```python
# src/data/loader.py

import pandas as pd
import os
from pathlib import Path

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
    test  = pd.read_csv(path / "UNSW_NB15_testing-set.csv")
    df = pd.concat([train, test], ignore_index=True)
    print(f"[OK] UNSW-NB15: {len(df):,} registros · {df.shape[1]} features")
    return df
```

#### 1.2 Análisis exploratorio (EDA)

```python
# En el notebook 01_exploratory_analysis.ipynb

# 1. Distribución de clases
import matplotlib.pyplot as plt
import seaborn as sns

def plot_class_distribution(df, label_col='label'):
    counts = df[label_col].value_counts()
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Conteos absolutos
    sns.barplot(x=counts.index, y=counts.values, ax=axes[0], palette='Set2')
    axes[0].set_title('Distribución de Clases (absoluta)')
    axes[0].tick_params(axis='x', rotation=45)
    
    # Porcentajes
    pct = (counts / len(df) * 100).round(2)
    sns.barplot(x=pct.index, y=pct.values, ax=axes[1], palette='Set2')
    axes[1].set_title('Distribución de Clases (%)')
    axes[1].tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    plt.savefig('docs/class_distribution.png', dpi=150)
    plt.show()

# 2. Valores faltantes y calidad
def data_quality_report(df):
    report = pd.DataFrame({
        'tipo':           df.dtypes,
        'nulos':          df.isnull().sum(),
        'nulos_pct':      (df.isnull().sum() / len(df) * 100).round(2),
        'infinitos':      df.isin([float('inf'), float('-inf')]).sum(),
        'unicos':         df.nunique(),
        'media':          df.mean(numeric_only=True),
        'std':            df.std(numeric_only=True),
    })
    return report

# 3. Matriz de correlación (top features)
def plot_correlation_matrix(df, n_features=20):
    corr = df.select_dtypes(include='number').corr()
    # Seleccionar los N features más correlacionados con la etiqueta
    mask = np.triu(np.ones_like(corr, dtype=bool))
    plt.figure(figsize=(14, 10))
    sns.heatmap(corr, mask=mask, cmap='coolwarm', center=0,
                linewidths=0.5, annot=False)
    plt.title('Matriz de Correlación de Features')
    plt.tight_layout()
    plt.savefig('docs/correlation_matrix.png', dpi=150)
    plt.show()
```

---

### Fase 2 · Preprocesamiento del Pipeline

**Objetivo:** Transformar los datos crudos en un formato limpio, normalizado y listo para selección de features.

**Duración estimada:** 1–2 semanas

**Notebook:** `notebooks/02_preprocessing.ipynb`

```python
# src/data/cleaner.py

import pandas as pd
import numpy as np

class DataCleaner:
    """Pipeline de limpieza de datos para NIDS."""

    def __init__(self, label_col: str = 'label'):
        self.label_col = label_col
        self.report = {}

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        print(f"[CLEANER] Inicio: {df.shape}")

        # 1. Eliminar columnas completamente vacías o constantes
        df = self._drop_empty_columns(df)

        # 2. Reemplazar valores infinitos por NaN
        df = df.replace([np.inf, -np.inf], np.nan)
        self.report['inf_replaced'] = df.isnull().sum().sum()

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

    def _drop_empty_columns(self, df):
        all_nan = df.columns[df.isnull().all()].tolist()
        df = df.drop(columns=all_nan)
        self.report['empty_cols_dropped'] = len(all_nan)
        return df

    def _drop_zero_variance(self, df):
        numeric = df.select_dtypes(include='number')
        zero_var = numeric.columns[numeric.std() == 0].tolist()
        df = df.drop(columns=zero_var)
        self.report['zero_var_cols_dropped'] = len(zero_var)
        return df
```

```python
# src/features/scaler.py

from sklearn.preprocessing import StandardScaler, LabelEncoder
import joblib
import numpy as np

class FeatureScaler:
    def __init__(self):
        self.scaler = StandardScaler()

    def fit_transform(self, X_train):
        return self.scaler.fit_transform(X_train)

    def transform(self, X):
        return self.scaler.transform(X)

    def save(self, path: str):
        joblib.dump(self.scaler, path)
        print(f"[SCALER] Guardado en {path}")

    def load(self, path: str):
        self.scaler = joblib.load(path)
        return self


class LabelEncoderWrapper:
    def __init__(self):
        self.encoder = LabelEncoder()
        self.classes_ = None

    def fit_transform(self, y):
        encoded = self.encoder.fit_transform(y)
        self.classes_ = self.encoder.classes_
        print(f"[ENCODER] Clases: {list(self.classes_)}")
        return encoded

    def inverse_transform(self, y_encoded):
        return self.encoder.inverse_transform(y_encoded)
```

---

### Fase 3 · Selección de Features con Extra Tree Classifier

**Objetivo:** Reducir el espacio de features de 84 a los K más relevantes de forma supervisada, mejorando la eficiencia del modelo y reduciendo overfitting.

**Duración estimada:** 3–5 días

**Notebook:** `notebooks/03_feature_selection.ipynb`

```python
# src/features/selector.py

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import ExtraTreesClassifier
import joblib

class ExtraTreeFeatureSelector:
    """
    Selección supervisada de features usando Extra Tree Classifier.
    Referencia metodológica: Farhan et al. (2025) - Scientific Reports.
    """

    def __init__(self, n_estimators: int = 200, n_features: int = 30,
                 random_state: int = 42):
        self.n_estimators = n_estimators
        self.n_features   = n_features
        self.random_state = random_state
        self.model        = None
        self.selected_features_ = None
        self.importances_        = None

    def fit(self, X_train: np.ndarray, y_train: np.ndarray,
            feature_names: list = None):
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
            selected_names = [feature_names[i] for i in self.selected_features_]
            print(f"[SELECTOR] Top {self.n_features} features: {selected_names}")

        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return X[:, self.selected_features_]

    def fit_transform(self, X_train, y_train, feature_names=None):
        return self.fit(X_train, y_train, feature_names).transform(X_train)

    def plot_importances(self, feature_names: list, top_n: int = 30,
                         save_path: str = None):
        indices = np.argsort(self.importances_)[::-1][:top_n]
        names   = [feature_names[i] for i in indices]
        values  = self.importances_[indices]

        plt.figure(figsize=(12, 6))
        plt.barh(names[::-1], values[::-1], color='steelblue')
        plt.xlabel('Importancia (reducción media de impureza)')
        plt.title(f'Top {top_n} Features — Extra Tree Classifier')
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150)
        plt.show()

    def save(self, path: str):
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: str):
        return joblib.load(path)
```

---

### Fase 4 · Diseño y Entrenamiento del Modelo CNN-LSTM

**Objetivo:** Implementar la arquitectura CNN-LSTM híbrida, entrenar con los datos preprocesados y exportar el modelo.

**Duración estimada:** 3–4 semanas

**Notebook:** `notebooks/04_model_cnn_lstm.ipynb`

```python
# src/models/cnn_lstm.py

import tensorflow as tf
from tensorflow.keras import layers, models, regularizers
from tensorflow.keras.callbacks import (
    EarlyStopping, ModelCheckpoint, ReduceLROnPlateau, TensorBoard
)

def build_cnn_lstm(
    n_features:      int,
    n_classes:       int   = 1,          # 1 = binario, >1 = multiclase
    conv_filters_1:  int   = 64,
    conv_filters_2:  int   = 128,
    kernel_size:     int   = 3,
    pool_size:       int   = 2,
    lstm_units_1:    int   = 128,
    lstm_units_2:    int   = 64,
    dropout_rate:    float = 0.3,
    dense_units:     int   = 64,
    l2_reg:          float = 0.001,
    learning_rate:   float = 0.001,
) -> tf.keras.Model:
    """
    Arquitectura CNN-LSTM híbrida para NIDS-IoT.

    Flujo:
        Input → Conv1D × 2 + MaxPooling + Dropout
              → LSTM × 2 + Dropout
              → Dense + Dropout
              → Output (Sigmoid | Softmax)
    """

    # Reshape requerido: (batch, features) → (batch, features, 1)
    inputs = layers.Input(shape=(n_features, 1), name='input')

    # ── BLOQUE CNN ──────────────────────────────────────────────────
    x = layers.Conv1D(
        filters=conv_filters_1, kernel_size=kernel_size,
        activation='relu', padding='same',
        kernel_regularizer=regularizers.l2(l2_reg),
        name='conv1d_1'
    )(inputs)
    x = layers.BatchNormalization(name='bn_1')(x)
    x = layers.MaxPooling1D(pool_size=pool_size, name='pool_1')(x)
    x = layers.Dropout(dropout_rate, name='drop_conv_1')(x)

    x = layers.Conv1D(
        filters=conv_filters_2, kernel_size=kernel_size,
        activation='relu', padding='same',
        kernel_regularizer=regularizers.l2(l2_reg),
        name='conv1d_2'
    )(x)
    x = layers.BatchNormalization(name='bn_2')(x)
    x = layers.MaxPooling1D(pool_size=pool_size, name='pool_2')(x)
    x = layers.Dropout(dropout_rate, name='drop_conv_2')(x)

    # ── BLOQUE LSTM ──────────────────────────────────────────────────
    x = layers.LSTM(
        lstm_units_1, return_sequences=True,
        kernel_regularizer=regularizers.l2(l2_reg),
        name='lstm_1'
    )(x)
    x = layers.Dropout(dropout_rate, name='drop_lstm_1')(x)

    x = layers.LSTM(
        lstm_units_2, return_sequences=False,
        kernel_regularizer=regularizers.l2(l2_reg),
        name='lstm_2'
    )(x)
    x = layers.Dropout(dropout_rate, name='drop_lstm_2')(x)

    # ── CLASIFICACIÓN ────────────────────────────────────────────────
    x = layers.Dense(
        dense_units, activation='relu',
        kernel_regularizer=regularizers.l2(l2_reg),
        name='dense_1'
    )(x)

    if n_classes == 1:
        outputs = layers.Dense(1, activation='sigmoid', name='output_binary')(x)
        loss    = 'binary_crossentropy'
        metrics = ['accuracy']
    else:
        outputs = layers.Dense(n_classes, activation='softmax',
                               name='output_multiclass')(x)
        loss    = 'sparse_categorical_crossentropy'
        metrics = ['accuracy']

    model = models.Model(inputs=inputs, outputs=outputs, name='CNN_LSTM_NIDS')
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss=loss,
        metrics=metrics
    )
    return model


def get_callbacks(model_path: str, log_dir: str, patience: int = 10) -> list:
    return [
        EarlyStopping(
            monitor='val_loss', patience=patience,
            restore_best_weights=True, verbose=1
        ),
        ModelCheckpoint(
            filepath=model_path, monitor='val_loss',
            save_best_only=True, verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_loss', factor=0.1,
            patience=5, min_lr=1e-6, verbose=1
        ),
        TensorBoard(log_dir=log_dir, histogram_freq=1),
    ]
```

---

### Fase 5 · Entrenamiento de Modelos Baseline

**Objetivo:** Entrenar modelos de comparación para demostrar que CNN-LSTM es superior en las métricas clave.

**Duración estimada:** 1–2 semanas

**Notebook:** `notebooks/05_baselines.ipynb`

```python
# src/models/baselines.py

from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier
import tensorflow as tf

BASELINES = {

    'Random Forest': RandomForestClassifier(
        n_estimators=200, max_depth=15,
        random_state=42, n_jobs=-1
    ),

    'XGBoost': XGBClassifier(
        n_estimators=200, max_depth=6,
        learning_rate=0.1, use_label_encoder=False,
        eval_metric='logloss', random_state=42,
        tree_method='hist', device='cuda'
    ),

    'DNN': None,    # Se construye dinámicamente con Keras

    'CNN solo': None,   # Conv1D sin LSTM

    'LSTM solo': None,  # LSTM sin CNN
}


def build_dnn(n_features, n_classes=1):
    """Baseline DNN: 3 capas Dense + ReLU + Dropout."""
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(n_features,)),
        tf.keras.layers.Dense(256, activation='relu'),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(128, activation='relu'),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(64, activation='relu'),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(
            1 if n_classes == 1 else n_classes,
            activation='sigmoid' if n_classes == 1 else 'softmax'
        ),
    ], name='DNN_baseline')
    model.compile(
        optimizer='adam',
        loss='binary_crossentropy' if n_classes == 1 else 'sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    return model
```

---

### Fase 6 · Evaluación Comparativa y Métricas

**Objetivo:** Calcular y comparar todas las métricas para todos los modelos. Generar las figuras que van en el paper.

**Duración estimada:** 1–2 semanas

**Notebook:** `notebooks/06_evaluation.ipynb`

```python
# src/evaluation/metrics.py

import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix,
    classification_report
)

def compute_fpr(y_true, y_pred) -> float:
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


def full_evaluation(model_name: str, y_true, y_pred, y_prob=None) -> dict:
    """Evaluación completa de un modelo."""
    results = {
        'Model':     model_name,
        'Accuracy':  round(accuracy_score(y_true, y_pred) * 100, 2),
        'Precision': round(precision_score(y_true, y_pred, average='weighted', zero_division=0) * 100, 2),
        'Recall':    round(recall_score(y_true, y_pred, average='weighted', zero_division=0) * 100, 2),
        'F1-Score':  round(f1_score(y_true, y_pred, average='weighted', zero_division=0) * 100, 2),
        'FPR':       round(compute_fpr(y_true, y_pred) * 100, 4),
    }
    if y_prob is not None:
        try:
            results['AUC-ROC'] = round(
                roc_auc_score(y_true, y_prob, multi_class='ovr', average='weighted'), 4
            )
        except Exception:
            results['AUC-ROC'] = None
    return results
```

---

### Fase 7 · Prototipo Funcional · Dashboard Streamlit

**Objetivo:** Construir el prototipo interactivo que demuestra el sistema funcionando en tiempo real ante el jurado.

**Duración estimada:** 2–3 semanas

**Archivo principal:** `dashboard/app.py`

```python
# dashboard/app.py

import streamlit as st
import pandas as pd
import numpy as np
import tensorflow as tf
import joblib
import plotly.express as px

# ── Configuración de página ──────────────────────────────────────────
st.set_page_config(
    page_title="NIDS-CNN-LSTM | Universidad Continental",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Carga de artefactos (con caché) ─────────────────────────────────
@st.cache_resource
def load_model():
    return tf.keras.models.load_model('dashboard/assets/model/cnn_lstm_nids.h5')

@st.cache_resource
def load_scaler():
    return joblib.load('dashboard/assets/scaler.pkl')

@st.cache_resource
def load_selector():
    return joblib.load('dashboard/assets/selector.pkl')

model    = load_model()
scaler   = load_scaler()
selector = load_selector()

ATTACK_LABELS = {
    0: '✅ Tráfico Benigno',
    1: '🔴 DDoS',
    2: '🟠 DoS',
    3: '🟡 BruteForce',
    4: '🟡 Spoofing',
    5: '🟠 Recon',
    6: '🔴 Mirai',
    7: '🔴 Web-based',
}

# ── Sidebar ──────────────────────────────────────────────────────────
with st.sidebar:
    st.image("docs/logo_uc.png", width=160)
    st.title("NIDS-CNN-LSTM")
    st.markdown("**Tesis · Ingeniería de Sistemas**")
    st.markdown("Universidad Continental · 2025")
    st.divider()
    mode = st.radio("Modo de detección", ["Binario", "Multiclase"])
    threshold = st.slider("Umbral de decisión (binario)", 0.1, 0.9, 0.5, 0.05)
    st.divider()
    st.markdown("**Dataset:** CIC IoT-DIAD 2024")
    st.markdown("**Modelo:** CNN-LSTM híbrido")

# ── Contenido principal ──────────────────────────────────────────────
st.title("🛡️ Sistema de Detección de Intrusiones en Redes IoT")
st.markdown("Clasifica tráfico de red IoT en tiempo real usando deep learning (CNN-LSTM)")

tab1, tab2, tab3 = st.tabs(["📤 Predicción", "📊 Métricas del Modelo", "📈 Comparación de Modelos"])

with tab1:
    st.header("Detección de Intrusiones")
    uploaded = st.file_uploader(
        "Sube un archivo CSV de tráfico de red (formato CIC IoT-DIAD)",
        type=['csv']
    )

    if uploaded:
        df = pd.read_csv(uploaded)
        st.success(f"Archivo cargado: {len(df):,} registros · {df.shape[1]} columnas")

        with st.spinner("Preprocesando y clasificando..."):
            try:
                # Preprocesamiento
                X = scaler.transform(df.select_dtypes(include='number').values)
                X = selector.transform(X)
                X = X.reshape(X.shape[0], X.shape[1], 1)

                # Inferencia
                probs = model.predict(X, batch_size=256, verbose=0)

                if mode == "Binario":
                    preds = (probs.flatten() > threshold).astype(int)
                    labels = ['✅ Benigno' if p == 0 else '🔴 Ataque' for p in preds]
                else:
                    preds  = np.argmax(probs, axis=1)
                    labels = [ATTACK_LABELS.get(p, 'Desconocido') for p in preds]

                df['Predicción']        = labels
                df['Probabilidad_max']  = probs.max(axis=1) if probs.ndim > 1 else probs.flatten()

                # Resultados
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Total registros", f"{len(df):,}")
                with col2:
                    n_attacks = sum(1 for l in labels if 'Benigno' not in l and '✅' not in l)
                    st.metric("Ataques detectados", f"{n_attacks:,}", delta=f"{n_attacks/len(df)*100:.1f}%")
                with col3:
                    st.metric("Tráfico benigno", f"{len(df)-n_attacks:,}")

                # Distribución de predicciones
                fig = px.pie(
                    names=df['Predicción'].value_counts().index,
                    values=df['Predicción'].value_counts().values,
                    title='Distribución de Clasificaciones',
                    color_discrete_sequence=px.colors.qualitative.Set2
                )
                st.plotly_chart(fig, use_container_width=True)

                # Tabla de resultados
                st.dataframe(
                    df[['Predicción', 'Probabilidad_max']].head(500),
                    use_container_width=True
                )

                # Descarga de resultados
                csv = df.to_csv(index=False)
                st.download_button("⬇️ Descargar resultados completos", csv,
                                   "nids_predicciones.csv", "text/csv")

            except Exception as e:
                st.error(f"Error en el procesamiento: {e}")
```

---

### Fase 8 · Validación Cruzada UNSW-NB15

**Objetivo:** Demostrar que el modelo CNN-LSTM generaliza en un dataset distinto al de entrenamiento — requisito para publicación en IEEE/Springer.

**Duración estimada:** 1 semana

**Notebook:** `notebooks/07_crossval_unswnb15.ipynb`

```python
# Aplicar el modelo entrenado en CIC IoT-DIAD 2024 directamente sobre UNSW-NB15

# IMPORTANTE: Solo se aplica el preprocesamiento (scaler + selector)
# El modelo NO se re-entrena. Se evalúa tal como fue entrenado.

# 1. Cargar UNSW-NB15
df_unsw = load_unsw_nb15('data/raw/unsw_nb15/')

# 2. Mapear etiquetas a binario (0=Normal, 1=Ataque)
# UNSW-NB15 tiene columna 'label' ya en binario

# 3. Seleccionar features comunes con CIC IoT-DIAD 2024
common_features = [f for f in df_unsw.columns 
                   if f in cic_feature_names and f != 'label']

# 4. Aplicar el mismo scaler entrenado en CIC
X_unsw = scaler.transform(df_unsw[common_features].values)
X_unsw = selector.transform(X_unsw)
X_unsw = X_unsw.reshape(X_unsw.shape[0], X_unsw.shape[1], 1)
y_unsw = df_unsw['label'].values

# 5. Evaluar
y_pred_unsw = (model.predict(X_unsw, batch_size=256).flatten() > 0.5).astype(int)
results_unsw = full_evaluation('CNN-LSTM (UNSW-NB15)', y_unsw, y_pred_unsw)
print(results_unsw)
```

---

### Fase 9 · Documentación y Preparación para Publicación

**Objetivo:** Preparar el código, notebooks y resultados para acompañar la tesis y el artículo científico.

**Duración estimada:** 3–4 semanas

#### 9.1 Checklist de reproducibilidad (requisito IEEE)

```
□ README.md completo con instrucciones de instalación y ejecución
□ requirements.txt con versiones exactas
□ config.yaml con todos los hiperparámetros usados
□ Semilla global documentada en todos los notebooks
□ Notebooks ejecutados de arriba abajo sin errores
□ Modelo exportado disponible (Google Drive / Hugging Face Hub)
□ Dataset: enlace de descarga + DOI referenciado
□ Figura de arquitectura del modelo (generada con plot_model)
□ Tabla comparativa completa en formato CSV y PNG
□ Learning curves de entrenamiento guardadas
□ Confusion matrix de todos los modelos
□ Curva ROC de todos los modelos
```

#### 9.2 Exportar figura de arquitectura del modelo

```python
# Requiere: pip install pydot graphviz
from tensorflow.keras.utils import plot_model

plot_model(
    model,
    to_file='docs/arquitectura_cnn_lstm.png',
    show_shapes=True,
    show_dtype=True,
    show_layer_names=True,
    rankdir='TB',               # Top-Bottom
    expand_nested=True,
    dpi=200
)
```

#### 9.3 Generar tabla comparativa final

```python
# src/evaluation/report.py
import pandas as pd

def generate_comparison_table(results: list[dict], save_path: str = None):
    """
    Genera la tabla comparativa de modelos lista para el paper.
    
    Args:
        results: Lista de dicts con métricas por modelo
        save_path: Ruta para guardar el CSV
    """
    df = pd.DataFrame(results)
    df = df.sort_values('F1-Score', ascending=False)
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
```

---

## Instalación

### Prerequisitos

- Python 3.11+
- Git
- 8 GB RAM mínimo (16 GB recomendado)
- GPU opcional (se puede usar Google Colab Pro de forma gratuita)

### Pasos de instalación local

```bash
# 1. Clonar el repositorio
git clone https://github.com/<usuario>/nids-cnn-lstm-iot-peru.git
cd nids-cnn-lstm-iot-peru

# 2. Crear entorno virtual
python -m venv .venv
source .venv/bin/activate     # Linux/Mac
# .venv\Scripts\activate      # Windows

# 3. Instalar dependencias
make setup
# o directamente:
pip install -r requirements.txt

# 4. Configurar variables de entorno
cp .env.example .env
# Editar .env con las rutas locales de los datasets

# 5. Verificar instalación
make test
```

### Uso en Google Colab (recomendado para entrenamiento)

```python
# Celda 1: Clonar repositorio
!git clone https://github.com/<usuario>/nids-cnn-lstm-iot-peru.git
%cd nids-cnn-lstm-iot-peru
!pip install -r requirements.txt -q

# Celda 2: Montar Google Drive para datasets y checkpoints
from google.colab import drive
drive.mount('/content/drive')

# Celda 3: Configurar rutas
import os
os.environ['DATA_DIR'] = '/content/drive/MyDrive/tesis/datasets/'
os.environ['MODEL_DIR'] = '/content/drive/MyDrive/tesis/models/'
```

---

## Uso Rápido

```bash
# Ejecutar pipeline completo de preprocesamiento
python -m src.data.cleaner --input data/raw/ --output data/processed/

# Entrenar el modelo CNN-LSTM
python -m src.models.cnn_lstm --config config.yaml --task binary

# Evaluar todos los modelos
python -m src.evaluation.report --models all --output experiments/

# Lanzar el dashboard
make dashboard
```

---

## Datasets

| Dataset | Año | Registros | Features | Tipos de Ataque | Descarga |
|---|---|---|---|---|---|
| CIC IoT-DIAD 2024 | 2024 | ~414,990 | 84 | 33 (7 cat.) | [UNB CIC](https://www.unb.ca/cic/datasets/iot-diad-2024.html) |
| UNSW-NB15 | 2015 | 257,673 | 43 | 9 | [UNSW Research](https://research.unsw.edu.au/projects/unsw-nb15-dataset) |

> **Nota:** Los datasets no se incluyen en el repositorio por su tamaño. Descárgalos directamente desde las fuentes oficiales y colócalos en `data/raw/` siguiendo la estructura indicada.

---

## Resultados Esperados

| Modelo | Accuracy | F1-Score | Recall | FPR | Dataset |
|---|---|---|---|---|---|
| **CNN-LSTM (propuesto)** | **≥99%** | **≥99%** | **≥99%** | **<5%** | CIC IoT-DIAD 2024 |
| 1D CNN (Hossain, 2025) | 99.53% | 99.53% | 99.53% | N/R | CIC IoT-DIAD 2024 |
| LSTM solo | ~99% | ~98% | ~98% | ~1.5% | CIC IoT-DIAD 2024 |
| DNN | ~99% | ~98% | ~98% | N/R | CIC IoT-DIAD 2024 |
| Random Forest | ~97% | ~97% | ~97% | ~3% | CIC IoT-DIAD 2024 |
| XGBoost | ~98% | ~97% | ~97% | ~2% | CIC IoT-DIAD 2024 |
| **CNN-LSTM (validación)** | **≥97.93%** | **≥97%** | **≥97%** | — | UNSW-NB15 |

---

## Referencias

```bibtex
@misc{gueriani2024,
  author = {Gueriani, A. and Kheddar, H. and Mazari, A.C.},
  title  = {Enhancing IoT Security with CNN and LSTM-Based IDS},
  year   = {2024},
  url    = {https://arxiv.org/abs/2405.18624}
}

@article{hossain2025,
  author  = {Hossain, Md. Alamgir},
  title   = {Deep learning-based intrusion detection for IoT networks},
  journal = {EURASIP Journal on Information Security},
  year    = {2025},
  doi     = {10.1186/s13635-025-00202-w}
}

@article{sinha2025,
  author  = {Sinha, P. and others},
  title   = {A high performance hybrid LSTM-CNN secure architecture for IoT},
  journal = {Scientific Reports},
  year    = {2025},
  doi     = {10.1038/s41598-025-94500-5}
}

@article{farhan2025,
  author  = {Farhan, M. and others},
  title   = {Network-based intrusion detection using deep learning},
  journal = {Scientific Reports},
  year    = {2025},
  doi     = {10.1038/s41598-025-08770-0}
}

@article{becerra2024,
  author  = {Becerra-Suárez, F.L. and others},
  title   = {Performance Evaluation of Deep Learning Models for Classifying Cybersecurity Attacks in IoT Networks},
  journal = {Informatics},
  year    = {2024},
  doi     = {10.3390/informatics11020032}
}
```

---

## Contribución

Este proyecto es parte de una tesis de pregrado. Las contribuciones son bienvenidas mediante:

1. Fork del repositorio
2. Crear una rama: `git checkout -b feature/mejora`
3. Commit: `git commit -m 'Add: descripción del cambio'`
4. Push: `git push origin feature/mejora`
5. Abrir un Pull Request

---

## Licencia

MIT License — ver [LICENSE](LICENSE) para detalles.

---

<div align="center">

**Universidad Continental · Facultad de Ingeniería · Ingeniería de Sistemas**

Huancayo, Perú · 2025–2026

*"Construyendo ciberseguridad para las infraestructuras críticas del Perú"*

</div>
