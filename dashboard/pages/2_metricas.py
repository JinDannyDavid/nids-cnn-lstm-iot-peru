import streamlit as st
import pandas as pd
import plotly.express as px
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parent.parent.parent))

st.title("📊 Métricas del Modelo")

st.markdown("""
Visualización detallada de las métricas de evaluación del modelo CNN-LSTM
y los modelos baseline.
""")

results_path = Path(__file__).parent.parent.parent / "experiments" / "comparison_table.csv"

if results_path.exists():
    df_results = pd.read_csv(results_path)
    
    # Selector de métrica
    metric = st.selectbox(
        "Métrica a visualizar",
        ['Accuracy', 'F1-Score', 'Recall', 'Precision', 'FPR', 'AUC-ROC']
    )
    
    # Gráfico de barras
    fig = px.bar(
        df_results.sort_values(metric, ascending=True),
        x=metric, y='Model', orientation='h',
        title=f'Comparación de {metric} por Modelo',
        color=metric, color_continuous_scale='Blues'
    )
    st.plotly_chart(fig, use_container_width=True)
    
    # Tabla completa
    st.subheader("Tabla Completa de Resultados")
    st.dataframe(df_results.sort_values('F1-Score', ascending=False), use_container_width=True)
    
    # Descargar CSV
    csv = df_results.to_csv(index=False)
    st.download_button("⬇️ Descargar tabla comparativa", csv,
                       "comparison_table.csv", "text/csv")
else:
    st.warning("No se encontró la tabla comparativa. Ejecuta el notebook `06_evaluation.ipynb` primero.")