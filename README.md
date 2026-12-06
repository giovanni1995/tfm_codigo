# Pronóstico de la saturación de PRB en la red LTE de CNT EP (Distrito Metropolitano de Quito)

Código del Trabajo Fin de Máster *Modelo predictivo basado en Machine Learning para el pronóstico de saturación de recursos radio (PRB) en la red móvil de CNT EP en el Distrito Metropolitano de Quito* (Máster Universitario en Inteligencia Artificial, UNIR).

Autores: Giovanni Guevara, Michael Lucas y Lenin Tipanluisa · Director: Alejandro Cervantes Rovira

El trabajo predice la utilización diaria de PRB de cada celda LTE a 30 y 60 días y, sobre esa predicción, aplica las reglas de alerta de la operadora para saber con antelación qué celdas van a saturarse. Se comparan tres modelos de referencia (ingenuo estacional, regresión lineal y Prophet) con XGBoost, TCN, PatchTST y una combinación de Prophet y XGBoost.

## Contenido del repositorio

| Fichero o carpeta | Contenido |
|---|---|
| `pipeline_tfm.ipynb` | Cuaderno principal. Ejecuta todo el trabajo de principio a fin: datos, modelos, alertas y evaluación. |
| `utils.py` | Funciones comunes: limpieza, partición temporal, modelos, reglas de alerta, métricas y figuras. El cuaderno solo las llama. |
| `convertir.py` | Convierte el Excel exportado del gestor de red a Parquet y CSV. |
| `requirements.txt` | Librerías necesarias. |
| `resultados/` | Tablas con todas las cifras de la memoria, hiperparámetros elegidos y `resumen_cifras.json`. |
| `figuras/` | Figuras generadas por el cuaderno. |
| `mlflow.db` | Registro de las ejecuciones en MLflow. |

Las carpetas `datos/` y `predicciones/` se crean al ejecutar el cuaderno y no se publican.

## Datos

Los datos de partida son contadores de rendimiento de la red de CNT EP y **no se publican por confidencialidad**. Tampoco se publican los datos limpios ni las predicciones.

Para ejecutar el código hace falta un fichero `Trafico DMQ.xlsx` (o `.parquet` / `.csv`) con una fila por celda y día y, al menos, estas columnas:

- `fecha`
- `cellID`
- `resource_block_utilizing_rate_dl` (utilización de PRB en el enlace descendente, en %)
- `resource_block_utilizing_rate_ul` (utilización de PRB en el enlace ascendente, en %)

## Cómo ejecutarlo

1. Crear un entorno con Python 3.11 e instalar las librerías:
   ```
   python -m venv venv
   venv\Scripts\activate        (en Linux o macOS: source venv/bin/activate)
   pip install -r requirements.txt
   ```
2. Copiar el fichero de datos en esta carpeta y convertirlo a Parquet:
   ```
   python convertir.py "Trafico DMQ.xlsx"
   ```
3. Abrir `pipeline_tfm.ipynb` con Jupyter y ejecutar todas las celdas.

Los parámetros del experimento están en la sección 0.2 del cuaderno. Los más útiles son:

- `RECALCULAR_*`: con `False`, si un resultado ya está guardado se carga en lugar de recalcularlo.
- `EJECUTAR_NEURALES`: con `False` se omiten TCN y PatchTST, que tardan bastante sin GPU.
- `MUESTRA_PROPHET`: un número de celdas para hacer pruebas rápidas; `None` para usar las 1.606.
- `REGLA`: `"RL-80"` (la del trabajo), `"RN-80"` o `"CNT-85"` (la original de la operadora).

La ejecución completa con todas las celdas tarda más de una hora en un equipo convencional, sobre todo por Prophet, que ajusta un modelo por celda (unos 40 minutos por enlace para los seis orígenes de prueba).

## Correspondencia entre el cuaderno y la memoria

| Sección del cuaderno | Apartado de la memoria |
|---|---|
| 0. Configuración del entorno | 3.3.3 Entorno común de experimentación |
| 1. Comprensión de los datos | 4.1 Descripción del conjunto de datos |
| 2. Preparación de los datos | 4.2 Calidad de los datos |
| 3. Análisis exploratorio | 4.3 Análisis exploratorio |
| 4. Reglas de alerta, episodios y partición | 4.4 Etiquetado y 4.5 Esquema final |
| 5. Modelos de referencia | 5.2 Modelos de referencia |
| 6. Modelos propuestos | 5.3 Modelos propuestos |
| 7. Evaluación | 5.4 Resultados y 5.5 Discusión (7.8: 5.6 Aplicabilidad) |
| 8. Cumplimiento de los objetivos | 6.1.1 Grado de cumplimiento |
| 9. Registro y reproducibilidad | Anexo A |

## Reproducibilidad

- Todos los parámetros se fijan en la sección 0 del cuaderno, con la semilla aleatoria 42.
- La sección 0.1 muestra las versiones de las librerías. La ejecución de la memoria usó Python 3.11, pandas 3.1, scikit-learn 1.9, Prophet 1.5, XGBoost 3.2, Optuna 5.0, SHAP 0.51, NeuralForecast 2.0, PyTorch 2.5 y MLflow 3.18.
- Cada paso guarda su resultado en un fichero con formato fijo. Las predicciones tienen siempre las columnas `modelo`, `enlace`, `celda`, `origen`, `fecha`, `horizonte` e `y_pred`. Si el fichero ya existe, el cuaderno lo carga y solo recalcula lo que ha cambiado.
- Todas las cifras que cita la memoria se guardan en `resultados/resumen_cifras.json`.
- Para consultar el registro de MLflow:
  ```
  mlflow ui --backend-store-uri sqlite:///mlflow.db
  ```
