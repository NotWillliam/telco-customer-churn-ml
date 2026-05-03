"""
Entrenamiento y evaluación de modelos para Telco Customer Churn.

Este script reproduce la lógica principal del notebook:
1. Carga y limpieza de datos.
2. Preprocesamiento de variables.
3. Entrenamiento de modelos de clasificación para Churn.
4. Entrenamiento de modelos de regresión para MonthlyCharges.
5. Exportación de métricas y gráficos a la carpeta results/.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression, LinearRegression, Ridge
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    RocCurveDisplay,
    confusion_matrix,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)


BASE_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = BASE_DIR / "data" / "Telco-Customer-Churn.csv"
RESULTS_DIR = BASE_DIR / "results"
FIGURES_DIR = RESULTS_DIR / "figures"

RESULTS_DIR.mkdir(exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def load_raw_data() -> pd.DataFrame:
    """Carga el dataset original desde la carpeta data/."""
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"No se encontró el dataset en {DATA_PATH}. "
            "Coloca Telco-Customer-Churn.csv dentro de la carpeta data/."
        )

    return pd.read_csv(DATA_PATH)


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Limpia el dataset convirtiendo TotalCharges a numérico y eliminando customerID."""
    df = df.copy()
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df = df.dropna(subset=["TotalCharges"])

    if "customerID" in df.columns:
        df = df.drop(columns=["customerID"])

    return df


def plot_eda(df: pd.DataFrame) -> None:
    """Genera gráficos básicos de análisis exploratorio."""
    plt.figure(figsize=(6, 4))
    sns.countplot(x="Churn", data=df)
    plt.title("Distribución de Fuga de Clientes (Churn)")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "churn_distribution.png", dpi=150)
    plt.close()

    corr = df.corr(numeric_only=True)
    plt.figure(figsize=(7, 5))
    sns.heatmap(corr, annot=True, fmt=".2f")
    plt.title("Matriz de correlación")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "correlation_matrix.png", dpi=150)
    plt.close()


def preprocess_for_classification(df: pd.DataFrame) -> pd.DataFrame:
    """Codifica variables categóricas y escala columnas numéricas para clasificación."""
    df = df.copy()

    label_cols = [
        "gender",
        "Partner",
        "Dependents",
        "PhoneService",
        "PaperlessBilling",
        "Churn",
    ]

    encoder = LabelEncoder()
    for col in label_cols:
        df[col] = encoder.fit_transform(df[col])

    df = pd.get_dummies(df, drop_first=True)

    scaler = StandardScaler()
    num_cols = ["tenure", "MonthlyCharges", "TotalCharges"]
    df[num_cols] = scaler.fit_transform(df[num_cols])

    return df


def preprocess_for_regression(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Prepara variables predictoras y objetivo para regresión de MonthlyCharges."""
    df = df.copy()

    label_cols = [
        "gender",
        "Partner",
        "Dependents",
        "PhoneService",
        "PaperlessBilling",
        "Churn",
    ]

    encoder = LabelEncoder()
    for col in label_cols:
        df[col] = encoder.fit_transform(df[col])

    df = pd.get_dummies(df, drop_first=True)

    # MonthlyCharges es el objetivo. Se excluye TotalCharges para evitar fuga de datos.
    y = df["MonthlyCharges"]
    X = df.drop(columns=["MonthlyCharges", "TotalCharges"])

    scaler = StandardScaler()
    if "tenure" in X.columns:
        X[["tenure"]] = scaler.fit_transform(X[["tenure"]])

    return X, y


def evaluate_classification_model(name: str, model, X_test, y_test) -> dict:
    """Calcula métricas principales de clasificación."""
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    return {
        "Modelo": name,
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred),
        "Recall": recall_score(y_test, y_pred),
        "F1-Score": f1_score(y_test, y_pred),
        "AUC-ROC": roc_auc_score(y_test, y_prob),
    }


def train_classification_models(df_class: pd.DataFrame) -> pd.DataFrame:
    """Entrena modelos de clasificación y guarda comparación de métricas."""
    X = df_class.drop(columns=["Churn"])
    y = df_class["Churn"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, random_state=42, class_weight="balanced"
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=6, random_state=42, class_weight="balanced"
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            min_samples_leaf=20,
            random_state=42,
            class_weight="balanced",
            n_jobs=-1,
        ),
    }

    results = []
    plt.figure(figsize=(8, 6))

    for name, model in models.items():
        model.fit(X_train, y_train)
        results.append(evaluate_classification_model(name, model, X_test, y_test))
        RocCurveDisplay.from_estimator(model, X_test, y_test, name=name)

    plt.title("Curvas ROC - Modelos de clasificación")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "classification_roc_curves.png", dpi=150)
    plt.close()

    df_metrics = pd.DataFrame(results).set_index("Modelo")
    df_metrics.to_csv(RESULTS_DIR / "metrics_classification.csv")

    # Gráfico comparativo de métricas.
    df_metrics[["Accuracy", "Precision", "Recall", "F1-Score", "AUC-ROC"]].plot(
        kind="bar", figsize=(10, 5)
    )
    plt.title("Comparación de métricas - Clasificación")
    plt.ylabel("Score")
    plt.ylim(0, 1.05)
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "classification_metrics.png", dpi=150)
    plt.close()

    return df_metrics


def evaluate_regression_model(name: str, y_test, y_pred) -> dict:
    """Calcula métricas principales de regresión."""
    return {
        "Modelo": name,
        "MAE": mean_absolute_error(y_test, y_pred),
        "RMSE": np.sqrt(mean_squared_error(y_test, y_pred)),
        "R2": r2_score(y_test, y_pred),
    }


def train_regression_models(X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    """Entrena modelos de regresión y guarda métricas comparativas."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )

    models = {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(alpha=10.0),
        "Random Forest Regressor": RandomForestRegressor(
            n_estimators=200,
            max_depth=12,
            min_samples_leaf=20,
            random_state=42,
            n_jobs=-1,
        ),
    }

    results = []
    best_predictions = None

    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        results.append(evaluate_regression_model(name, y_test, y_pred))

        if name == "Linear Regression":
            best_predictions = y_pred

    df_metrics = pd.DataFrame(results).set_index("Modelo")
    df_metrics.to_csv(RESULTS_DIR / "metrics_regression.csv")

    # Gráfico comparativo de regresión.
    df_metrics[["MAE", "RMSE"]].plot(kind="bar", figsize=(9, 5))
    plt.title("Comparación de errores - Regresión")
    plt.ylabel("Error")
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "regression_errors.png", dpi=150)
    plt.close()

    plt.figure(figsize=(6, 5))
    plt.scatter(y_test, best_predictions, alpha=0.3, s=10)
    lim = max(y_test.max(), best_predictions.max())
    plt.plot([0, lim], [0, lim], linestyle="--")
    plt.xlabel("MonthlyCharges real")
    plt.ylabel("MonthlyCharges predicho")
    plt.title("Linear Regression - Real vs Predicho")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "regression_real_vs_predicted.png", dpi=150)
    plt.close()

    df_metrics[["R2"]].plot(kind="bar", figsize=(8, 5), legend=False)
    plt.title("R² por modelo de regresión")
    plt.ylabel("R²")
    plt.ylim(0, 1.05)
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "regression_r2.png", dpi=150)
    plt.close()

    return df_metrics


def main() -> None:
    """Función principal del proyecto."""
    raw_df = load_raw_data()
    clean_df = clean_data(raw_df)

    plot_eda(clean_df)

    df_class = preprocess_for_classification(clean_df)
    classification_metrics = train_classification_models(df_class)

    X_reg, y_reg = preprocess_for_regression(clean_df)
    regression_metrics = train_regression_models(X_reg, y_reg)

    print("\n=== Métricas de clasificación ===")
    print(classification_metrics.round(4))

    print("\n=== Métricas de regresión ===")
    print(regression_metrics.round(4))

    print(f"\nResultados guardados en: {RESULTS_DIR}")


if __name__ == "__main__":
    main()
