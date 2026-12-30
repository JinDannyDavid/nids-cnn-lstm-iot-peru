.PHONY: setup test lint clean dashboard notebook mlflow help

# Default target
help:
	@echo "Comandos disponibles:"
	@echo "  make setup      - Instalar dependencias de producción y desarrollo"
	@echo "  make test       - Ejecutar tests con coverage"
	@echo "  make lint       - Formatear código con black y verificar con flake8"
	@echo "  make clean      - Limpiar archivos de cache y compilación"
	@echo "  make dashboard  - Lanzar dashboard Streamlit en puerto 8501"
	@echo "  make notebook   - Lanzar Jupyter Notebook"
	@echo "  make mlflow     - Lanzar MLflow UI en puerto 5000"

# Instalar dependencias
setup:
	pip install -r requirements.txt -r requirements-dev.txt

# Ejecutar tests
test:
	pytest tests/ --cov=src --cov-report=term-missing -v

# Lint y formato
lint:
	black src/ dashboard/ tests/
	flake8 src/ dashboard/ tests/ --max-line-length=100

# Limpiar archivos temporales
clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -name "*.pyc" -delete 2>/dev/null || true
	find . -name ".ipynb_checkpoints" -type d -exec rm -rf {} + 2>/dev/null || true

# Lanzar dashboard Streamlit
dashboard:
	streamlit run dashboard/app.py --server.port 8501

# Lanzar Jupyter Notebook
notebook:
	jupyter notebook notebooks/

# Lanzar MLflow UI
mlflow:
	mlflow ui --port 5000 --backend-store-uri file:experiments/mlflow

# Verificar instalación
verify:
	python -c "import tensorflow as tf; print(f'TensorFlow: {tf.__version__}')"
	python -c "import sklearn; print(f'Scikit-learn: {sklearn.__version__}')"
	python -c "import pandas; print(f'Pandas: {pandas.__version__}')"
	python -c "import streamlit; print(f'Streamlit: {streamlit.__version__}')"