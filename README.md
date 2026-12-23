# OLIST CRM IA: alerta temprana de clientes insatisfechos

**ACA N.° 1, Aprendizaje Automático** · Especialización en Inteligencia Artificial, CUN · Docente: Hamilton Rivera Flor
Tema 2: CRM y Retención · Dataset: Brazilian E-Commerce Public Dataset by Olist

Estima, el día en que se envía la encuesta de satisfacción, qué clientes la responderán con 1 o 2 estrellas, para que el equipo de CRM sepa a quién contactar primero.

> Proyecto académico de la CUN. No es un producto oficial de Olist ni está afiliado a la empresa.

## Resultados en prueba (14.495 pedidos, julio y agosto de 2018)

| Modelo | PR-AUC | ROC-AUC | F1 | Captura al 10 % |
|---|---|---|---|---|
| Regresión logística | 0,406 | 0,734 | 0,424 | 40,5 % |
| **LightGBM (recomendado)** | **0,445** | **0,752** | 0,455 | **42,9 %** |
| Red neuronal (MLP con embeddings) | 0,436 | 0,743 | 0,455 | 42,6 % |

Un modelo al azar tendría PR-AUC de 0,110. *Captura*: insatisfechos alcanzados al contactar al 10 % de los pedidos con mayor riesgo.

## Archivos

| Archivo | Contenido |
|---|---|
| `ACA1_Olist_Insatisfaccion.ipynb` | Exploración, limpieza, variables, modelos, evaluación y exportación |
| `app.py` | Aplicación de Streamlit |
| `utils.py` | Preprocesamiento y predicción, compartidos por el notebook y la app |
| `modelos/` | Los tres modelos entrenados, el preprocesador y las métricas |
| `datos/pedidos_prueba.parquet` | Pedidos de prueba que muestra la app |
| `poster/` | Generador del póster y capturas |
| `Poster_ACA1_Olist.pdf` | Póster |

## Ejecutar la app

```
pip install -r requirements.txt
streamlit run app.py
```

## Reproducir el entrenamiento

1. Descarga el dataset de Kaggle (`olistbr/brazilian-ecommerce`) y descomprime los 9 CSV en una carpeta `DATASET_OLIST`, junto al notebook o un nivel arriba.
2. Instala las dependencias: `pip install -r requirements-notebook.txt` (Python 3.12).
3. Ejecuta el notebook completo. Tarda unos dos minutos.

## Publicar en Streamlit Community Cloud

En https://share.streamlit.io elige **Create app**, el repositorio, la rama `main` y el archivo `app.py`. En *Advanced settings* selecciona Python 3.12. `packages.txt` instala la librería de sistema que necesita LightGBM.

## Referencia

Olist. (2018). *Brazilian E-Commerce Public Dataset by Olist* [Conjunto de datos]. Kaggle.
