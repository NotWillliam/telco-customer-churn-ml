# Predicción de Churn de Clientes en Telecomunicaciones

## Resumen del problema

Este proyecto analiza el dataset **Telco Customer Churn**, el cual contiene información demográfica, servicios contratados y datos de facturación de clientes de una empresa de telecomunicaciones. El objetivo principal es construir modelos de Machine Learning que permitan predecir si un cliente tiene probabilidad de abandonar el servicio, fenómeno conocido como **Churn**.

La predicción de churn es importante porque permite a la empresa identificar clientes en riesgo y aplicar estrategias de retención antes de que cancelen el servicio.

Además del problema de clasificación, se implementó un segundo enfoque de regresión para predecir el valor de **MonthlyCharges** a partir de características del cliente y del contrato.

## Dataset

- **Nombre:** Telco Customer Churn
- **Fuente:** Kaggle
- **Registros:** aproximadamente 7,043 clientes
- **Variables:** 21 columnas originales
- **Variable objetivo de clasificación:** `Churn`
- **Variable objetivo de regresión:** `MonthlyCharges`

> Nota: por restricciones de distribución, el archivo `Telco-Customer-Churn.csv` debe colocarse manualmente en la carpeta `data/` antes de ejecutar el proyecto.

## Estructura del repositorio

```text
.
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   └── Telco-Customer-Churn.csv          # Dataset requerido, no incluido
├── notebooks/
│   └── ACTIVIDAD2_GRUPO_9_v3.ipynb       # Notebook original del análisis
├── src/
│   └── train_models.py                   # Script comentado para entrenamiento y evaluación
└── results/
    ├── metrics_classification.csv        # Se genera al ejecutar el script
    ├── metrics_regression.csv            # Se genera al ejecutar el script
    └── figures/                          # Gráficos generados
```

## Metodología

El proceso seguido en el notebook y en el script se divide en las siguientes etapas:

1. **Carga del dataset** desde `Telco-Customer-Churn.csv`.
2. **Análisis exploratorio de datos**, revisando tipos de variables, valores nulos, estadísticas descriptivas y distribución de la variable objetivo.
3. **Limpieza de datos**, convirtiendo `TotalCharges` a formato numérico, eliminando registros con valores faltantes y removiendo `customerID` por ser un identificador sin valor predictivo.
4. **Preprocesamiento**, aplicando:
   - `LabelEncoder` para variables binarias.
   - `One-Hot Encoding` para variables categóricas con más de dos clases.
   - `StandardScaler` para variables numéricas como `tenure`, `MonthlyCharges` y `TotalCharges`.
5. **División entrenamiento/prueba**, usando una proporción 80/20 y `stratify=y` para mantener la proporción de clases en el problema de clasificación.
6. **Entrenamiento de modelos de clasificación** para predecir `Churn`.
7. **Entrenamiento de modelos de regresión** para predecir `MonthlyCharges`.
8. **Evaluación mediante métricas y gráficos comparativos**.

## Modelos implementados

### Clasificación

Se entrenaron tres modelos para predecir si un cliente abandonará el servicio:

| Modelo | Descripción |
|---|---|
| Logistic Regression | Modelo base interpretable y rápido. |
| Decision Tree | Modelo basado en reglas, fácil de visualizar. |
| Random Forest | Ensamble robusto que mejora la estabilidad del árbol de decisión. |

Debido al desbalanceo de clases, donde aproximadamente el **26.54%** de los clientes pertenece a la clase `Churn = Yes`, se priorizaron métricas como **Recall**, **F1-Score** y **AUC-ROC**, además de Accuracy.

### Regresión

Se entrenaron tres modelos para predecir el cargo mensual del cliente:

| Modelo | Descripción |
|---|---|
| Linear Regression | Modelo base de regresión lineal. |
| Ridge Regression | Regresión lineal con regularización L2. |
| Random Forest Regressor | Ensamble no lineal para capturar relaciones complejas. |

## Resultados de clasificación

| Modelo | Accuracy | Precision | Recall | F1-Score | AUC-ROC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.7257 | 0.4901 | 0.7941 | 0.6061 | 0.8355 |
| Decision Tree | 0.7420 | 0.5094 | 0.7941 | 0.6207 | 0.8306 |
| Random Forest | 0.7491 | 0.5183 | 0.7941 | 0.6272 | 0.8413 |

### Interpretación

El modelo **Random Forest** obtuvo el mejor desempeño general en clasificación, con el mayor **F1-Score** y el mayor **AUC-ROC**. Aunque los tres modelos obtuvieron el mismo Recall, Random Forest logró un mejor equilibrio entre precisión y recuperación de clientes en riesgo de abandono.

## Resultados de regresión

| Modelo | MAE | RMSE | R² |
|---|---:|---:|---:|
| Linear Regression | 0.7839 | 1.0393 | 0.9988 |
| Ridge Regression | 0.7904 | 1.0494 | 0.9988 |
| Random Forest Regressor | 1.6555 | 2.2757 | 0.9941 |

### Interpretación

El mejor modelo de regresión fue **Linear Regression**, ya que obtuvo el menor RMSE y un R² de 0.9988. Esto indica que las variables utilizadas explican casi toda la variabilidad del cargo mensual. Sin embargo, este resultado debe interpretarse con cuidado, ya que algunas variables del dataset pueden estar altamente relacionadas con `MonthlyCharges`.

## Resultados visuales y métricas

El proyecto genera los siguientes resultados visuales:

- Distribución de la variable objetivo `Churn`.
- Matriz de correlación.
- Matrices de confusión para modelos de clasificación.
- Curvas ROC.
- Comparación de métricas de clasificación.
- Gráficos Real vs Predicho para regresión.
- Distribución de residuos.
- Comparación de MAE, RMSE y R².

Los gráficos se guardan automáticamente en:

```text
results/figures/
```

Las métricas se guardan automáticamente en:

```text
results/metrics_classification.csv
results/metrics_regression.csv
```

## Cómo ejecutar el proyecto

### 1. Clonar el repositorio

```bash
git clone <url-del-repositorio>
cd telco-churn-repository
```

### 2. Crear un entorno virtual

```bash
python -m venv venv
```

En Windows:

```bash
venv\Scripts\activate
```

En Linux/Mac:

```bash
source venv/bin/activate
```

### 3. Instalar dependencias

```bash
pip install -r requirements.txt
```

### 4. Agregar el dataset

Colocar el archivo:

```text
Telco-Customer-Churn.csv
```

dentro de la carpeta:

```text
data/
```

### 5. Ejecutar el script principal

```bash
python src/train_models.py
```

## Conclusiones

- El dataset presenta un desbalance moderado, con una mayoría de clientes que no abandonan el servicio.
- Para el problema de clasificación, **Random Forest** fue el modelo más recomendable porque alcanzó el mejor F1-Score y AUC-ROC.
- La métrica Recall es especialmente importante en este caso, ya que interesa detectar la mayor cantidad posible de clientes que podrían cancelar el servicio.
- Para el problema de regresión, **Linear Regression** obtuvo el mejor rendimiento, con el menor RMSE y un R² muy alto.
- El análisis permite apoyar decisiones de negocio orientadas a campañas de retención, identificación de clientes en riesgo y análisis del comportamiento de facturación.

## Integrantes

- Grupo 9
- Integrantes: WILLIAM ANTONIO ANDRADE CASANOVA, HENRY EDUARDO MEDINA CASTILLO, ANTHONY WILLIAM MADEZCO POSADA
