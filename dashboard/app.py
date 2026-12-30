import streamlit as st
import pandas as pd
import numpy as np
import tensorflow as tf
import joblib
import plotly.express as px
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parent.parent))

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
    model_path = Path(__file__).parent / "assets" / "model" / "cnn_lstm_nids.h5"
    if model_path.exists():
        return tf.keras.models.load_model(model_path)
    return None

@st.cache_resource
def load_scaler():
    scaler_path = Path(__file__).parent / "assets" / "scaler.pkl"
    if scaler_path.exists():
        return joblib.load(scaler_path)
    return None

@st.cache_resource
def load_selector():
    selector_path = Path(__file__).parent / "assets" / "selector.pkl"
    if selector_path.exists():
        return joblib.load(selector_path)
    return None

@st.cache_resource
def load_label_encoder():
    encoder_path = Path(__file__).parent / "assets" / "label_encoder.pkl"
    if encoder_path.exists():
        return joblib.load(encoder_path)
    return None

model = load_model()
scaler = load_scaler()
selector = load_selector()
label_encoder = load_label_encoder()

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
    st.image("https://www.ucontinental.edu.pe/wp-content/uploads/2022/03/logo-ucontinental.png", width=160)
    st.title("NIDS-CNN-LSTM")
    st.markdown("**Tesis · Ingeniería de Sistemas**")
    st.markdown("Universidad Continental · 2025")
    st.divider()
    
    if model is None:
        st.warning("⚠️ Modelo no encontrado. Entrena primero el modelo.")
        st.stop()
    
    mode = st.radio("Modo de detección", ["Binario", "Multiclase"])
    threshold = st.slider("Umbral de decisión (binario)", 0.1, 0.9, 0.5, 0.05)
    st.divider()
    st.markdown("**Dataset:** CIC IoT-DIAD 2024")
    st.markdown("**Modelo:** CNN-LSTM híbrido")
    st.markdown("**Features:** 30 (Extra Tree Selector)")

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
                    preds = np.argmax(probs, axis=1)
                    labels = [ATTACK_LABELS.get(p, 'Desconocido') for p in preds]

                df['Predicción'] = labels
                df['Probabilidad_max'] = probs.max(axis=1) if probs.ndim > 1 else probs.flatten()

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

with tab2:
    st.header("Métricas del Modelo Entrenado")
    
    # Cargar resultados de evaluación si existen
    results_path = Path(__file__).parent.parent / "experiments" / "comparison_table.csv"
    if results_path.exists():
        df_results = pd.read_csv(results_path)
        st.dataframe(df_results, use_container_width=True)
        
        # Gráfica comparativa
        fig = px.bar(
            df_results.sort_values('F1-Score', ascending=True),
            x='F1-Score', y='Model', orientation='h',
            title='Comparación de F1-Score por Modelo',
            color='F1-Score', color_continuous_scale='Blues'
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Ejecuta el notebook 06_evaluation.ipynb para generar la tabla comparativa.")

with tab3:
    st.header("Comparación de Modelos")
    st.markdown("""
    | Modelo | Accuracy | F1-Score | Recall | FPR | Dataset |
    |---|---|---|---|---|---|
    | **CNN-LSTM (propuesto)** | **≥99%** | **≥99%** | **≥99%** | **<5%** | CIC IoT-DIAD 2024 |
    | 1D CNN (Hossain, 2025) | 99.53% | 99.53% | 99.53% | N/R | CIC IoT-DIAD 2024 |
    | LSTM solo | ~99% | ~98% | ~98% | ~1.5% | CIC IoT-DIAD 2024 |
    | DNN | ~99% | ~98% | ~98% | N/R | CIC IoT-DIAD 2024 |
    | Random Forest | ~97% | ~97% | ~97% | ~3% | CIC IoT-DIAD 2024 |
    | XGBoost | ~98% | ~97% | ~97% | ~2% | CIC IoT-DIAD 2024 |
    | **CNN-LSTM (validación)** | **≥97.93%** | **≥97%** | **≥97%** | — | UNSW-NB15 |
    """)