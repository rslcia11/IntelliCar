# 🚗 IntelliCar Pro v7.0 - Elite Market Hunter

![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.31-FF4B4B.svg)
![XGBoost](https://img.shields.io/badge/XGBoost-Powered-green.svg)

**IntelliCar Pro** es una plataforma avanzada de minería de datos aplicada al mercado automotriz ecuatoriano. Utiliza Machine Learning para predecir precios, detectar estafas y ofrecer una búsqueda semántica de nivel profesional.

## 🌟 Características Principales

- **Cerebro Predictivo**: Modelo XGBoost entrenado con miles de datos reales para valoraciones precisas.
- **Blindaje Anti-Fraude**: Algoritmo de sanidad que filtra automáticamente anuncios con precios irreales.
- **Búsqueda Semántica**: Buscador universal que entiende lenguaje natural (Marcas, Modelos, Tipos, KM, Precios).
- **Análisis de Depreciación**: Proyecciones de valor a 1 y 2 años.
- **Market Bridge**: Conexión directa con anuncios reales en portales de venta.

## 🛠️ Estructura del Repositorio

- `app_precio.py`: Aplicación principal (Interfaz de Usuario).
- `modelo_final.pkl`: Modelo de inteligencia entrenado.
- `ui_metadata.pkl`: Metadatos y diccionarios de mapeo del mercado.
- `requirements.txt`: Dependencias del sistema.
- `AvanceProyectoEdaClusterizacion_(1).ipynb`: Cuaderno de investigación y entrenamiento del modelo (Jupyter Notebook).
- `generate_meta.py`: Script para la generación de metadatos de UI.

## 🚀 Instalación y Ejecución

1. Clonar el repositorio.
2. Instalar dependencias:

   ```bash
   pip install -r requirements.txt
   ```

3. Ejecutar la aplicación:

   ```bash
   streamlit run app_precio.py
   ```

## 📈 Metodología

El proyecto sigue el ciclo de vida de **Minería de Datos**:

1. **EDA**: Análisis exploratorio detallado del mercado automotriz.
2. **Modelado**: Comparación de algoritmos y selección de XGBoost por su alta precisión.
3. **Validación**: Pruebas de inferencia y optimización del Error Absoluto Medio (MAE).

---
Desarrollado para la materia de **Minería de Datos**.
