import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parent.parent.parent))

st.title("📈 Comparación Detallada de Modelos")

st.markdown("""
Análisis comparativo entre el modelo CNN-LSTM propuesto y los modelos baseline
(Random Forest, XGBoost, DNN, CNN solo, LSTM solo).
""")

results_path = Path(__file__).parent.parent.parent / "experiments" / "comparison_table.csv"

if results_path.exists():
    df_results = pd.read_csv(results_path)
    
    # Radar chart para comparación multi-métrica
    st.subheader("Radar Chart: Comparación Multi-Métrica")
    
    metrics = ['Accuracy', 'F1-Score', 'Recall', 'Precision']
    # Normalizar FPR (menor es mejor) -> invertir para radar
    df_radar = df_results.copy()
    if 'FPR' in df_radar.columns:
        max_fpr = df_radar['FPR'].max()
        df_radar['FPR_inv'] = (max_fpr - df_radar['FPR']) / max_fpr * 100
        metrics_radar = metrics + ['FPR_inv']
    else:
        metrics_radar = metrics
    
    fig = go.Figure()
    for _, row in df_radar.iterrows():
        values = [row[m] for m in metrics_radar]
        values += values[:1]  # Cerrar el polígono
        theta = metrics_radar + [metrics_radar[0]]
        
        fig.add_trace(go.Scatterpolar(
            r=values,
            theta=theta,
            fill='toself',
            name=row['Model']
        ))
    
    fig.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
        showlegend=True,
        title="Comparación Multi-Métrica (mayor es mejor)"
    )
    st.plotly_chart(fig, use_container_width=True)
    
    # Tabla de diferencias vs CNN-LSTM
    st.subheader("Diferencias respecto al CNN-LSTM (propuesto)")
    
    cnn_lstm_row = df_results[df_results['Model'] == 'CNN-LSTM']
    if len(cnn_lstm_row) > 0:
        cnn_lstm = cnn_lstm_row.iloc[0]
        diff_data = []
        for _, row in df_results.iterrows():
            if row['Model'] != 'CNN-LSTM':
                diff = {
                    'Modelo': row['Model'],
                    'Δ Accuracy': round(row['Accuracy'] - cnn_lstm['Accuracy'], 2),
                    'Δ F1-Score': round(row['F1-Score'] - cnn_lstm['F1-Score'], 2),
                    'Δ Recall': round(row['Recall'] - cnn_lstm['Recall'], 2),
                    'Δ Precision': round(row['Precision'] - cnn_lstm['Precision'], 2),
                    'Δ FPR': round(row['FPR'] - cnn_lstm['FPR'], 4),
                }
                diff_data.append(diff)
        
        df_diff = pd.DataFrame(diff_data)
        st.dataframe(df_diff, use_container_width=True)
else:
    st.warning("No se encontró la tabla comparativa. Ejecuta el notebook `06_evaluation.ipynb` primero.")