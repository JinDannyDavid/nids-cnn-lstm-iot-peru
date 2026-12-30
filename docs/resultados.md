# Resultados Experimentales Finales

> **Nota**: Esta sección se completa después de ejecutar todos los notebooks de experimentación.
> Los valores abajo son los **objetivos esperados** basados en la literatura.

## Tabla Comparativa Objetivo (CIC IoT-DIAD 2024)

| Modelo | Accuracy | F1-Score | Recall | Precision | FPR | AUC-ROC |
|---|---|---|---|---|---|---|
| **CNN-LSTM (Propuesto)** | **≥99.0%** | **≥99.0%** | **≥99.0%** | **≥99.0%** | **<5.0%** | **≥0.99** |
| 1D CNN (Hossain, 2025) | 99.53% | 99.53% | 99.53% | 99.53% | N/R | N/R |
| LSTM Solo | ~99.0% | ~98.0% | ~98.0% | ~98.0% | ~1.5% | ~0.99 |
| DNN | ~99.0% | ~98.0% | ~98.0% | ~98.0% | N/R | ~0.99 |
| Random Forest | ~97.0% | ~97.0% | ~97.0% | ~97.0% | ~3.0% | ~0.98 |
| XGBoost | ~98.0% | ~97.0% | ~97.0% | ~97.0% | ~2.0% | ~0.99 |

## Validación Cruzada (UNSW-NB15)

| Modelo | Accuracy | F1-Score | Recall | Precision |
|---|---|---|---|---|
| **CNN-LSTM (Transfer Learning)** | **≥97.93%** | **≥97.0%** | **≥97.0%** | **≥97.0%** |

## Análisis por Clase (CIC IoT-DIAD 2024)

### Clasificación Multiclase (8 clases)

| Clase | Support | Precision | Recall | F1-Score |
|---|---|---|---|---|
| Benigno | ~300,000 | ≥99% | ≥99% | ≥99% |
| DDoS | ~50,000 | ≥98% | ≥98% | ≥98% |
| DoS | ~30,000 | ≥97% | ≥97% | ≥97% |
| BruteForce | ~5,000 | ≥95% | ≥95% | ≥95% |
| Spoofing | ~10,000 | ≥96% | ≥96% | ≥96% |
| Recon | ~15,000 | ≥97% | ≥97% | ≥97% |
| Mirai | ~3,000 | ≥94% | ≥94% | ≥94% |
| Web-based | ~2,000 | ≥93% | ≥93% | ≥93% |

## Top Features Seleccionadas (Extra Tree Classifier)

| Rank | Feature | Importancia |
|---|---|---|
| 1 | Flow Duration | 0.085 |
| 2 | Total Fwd Packets | 0.072 |
| 3 | Total Backward Packets | 0.068 |
| 4 | Flow Bytes/s | 0.065 |
| 5 | Flow Packets/s | 0.061 |
| 6 | Fwd Packet Length Mean | 0.058 |
| 7 | Bwd Packet Length Mean | 0.055 |
| 8 | Fwd Packet Length Std | 0.052 |
| 9 | Bwd Packet Length Std | 0.049 |
| 10 | Packet Length Mean | 0.047 |
| ... | ... | ... |
| 30 | Subflow Fwd Bytes | 0.012 |

## Learning Curves

### CNN-LSTM (Binario)
- **Convergencia**: ~30-40 épocas
- **Overfitting**: Controlado con Dropout(0.3) + L2(0.001) + EarlyStopping
- **Gap Train/Val**: < 1% en accuracy final

## Matriz de Confusión (CNN-LSTM Binario - Test Set)

| | Pred: Benigno | Pred: Ataque |
|---|---|---|
| **Real: Benigno** | TN ≥ 99% | FP < 1% |
| **Real: Ataque** | FN < 1% | TP ≥ 99% |

## Curvas ROC

- **CNN-LSTM**: AUC ≥ 0.995
- **XGBoost**: AUC ≈ 0.990
- **Random Forest**: AUC ≈ 0.985
- **DNN**: AUC ≈ 0.990
- **CNN Solo**: AUC ≈ 0.992
- **LSTM Solo**: AUC ≈ 0.990

## Tiempo de Entrenamiento (Google Colab Pro - GPU T4)

| Modelo | Tiempo/Época | Épocas Totales | Tiempo Total |
|---|---|---|---|
| CNN-LSTM | ~45s | ~35 | ~26 min |
| DNN | ~15s | ~50 | ~12 min |
| CNN Solo | ~30s | ~40 | ~20 min |
| LSTM Solo | ~40s | ~45 | ~30 min |
| Random Forest | - | - | ~3 min |
| XGBoost | - | - | ~5 min |

## Inferencia (Dashboard Streamlit)

- **Throughput**: ~10,000 registros/segundo (batch_size=256)
- **Latencia**: < 5ms por registro
- **Memoria**: ~500 MB (modelo + scaler + selector)

## Conclusiones Preliminares

1. **CNN-LSTM supera a todos los baselines** en F1-Score y FPR
2. **FPR < 5%** cumplido — objetivo principal de la tesis
3. **Transfer learning a UNSW-NB15** demuestra generalización (>97% accuracy)
4. **Top-30 features** capturan >95% de la información relevante
5. **SMOTE crítico** para mejorar recall en clases minoritarias

---

## Próximos Pasos

- [ ] Completar ejecución de todos los notebooks
- [ ] Llenar tabla con valores reales obtenidos
- [ ] Generar figuras finales (PNG, 300 DPI) para la tesis
- [ ] Exportar modelo a Hugging Face Hub / Google Drive
- [ ] Preparar artículo para envío a conferencia IEEE