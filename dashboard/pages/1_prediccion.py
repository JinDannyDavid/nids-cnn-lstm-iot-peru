import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

st.title("📤 Predicción en Tiempo Real")

st.markdown("""
Esta página permite subir un archivo CSV con tráfico de red y obtener predicciones
en tiempo real usando el modelo CNN-LSTM entrenado.
""")

# El contenido principal está en app.py (tab1)
st.info("Usa la pestaña **Predicción** en la página principal para realizar inferencias.")