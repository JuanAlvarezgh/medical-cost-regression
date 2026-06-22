"""Regresion logistica para clasificar costos medicos altos."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def _xy(df):
    columnas = [c for c in df.columns if c not in ("cargos", "costo_alto")]
    return df[columnas].astype(float), df["costo_alto"].astype(int)


def ajustar_logistica(df, semilla=42):
    """Ajusta la logistica y devuelve (modelo, escalador, X_prueba, y_prueba, columnas)."""
    X, y = _xy(df)
    X_ent, X_prueba, y_ent, y_prueba = train_test_split(
        X, y, test_size=0.25, random_state=semilla, stratify=y
    )
    escalador = StandardScaler().fit(X_ent)
    modelo = LogisticRegression(max_iter=1000).fit(escalador.transform(X_ent), y_ent)
    return modelo, escalador, X_prueba, y_prueba, list(X.columns)


def metricas(modelo, escalador, X_prueba, y_prueba) -> dict:
    """Calcula precision, recall, F1, AUC y matriz de confusion."""
    from sklearn.metrics import f1_score, precision_score, recall_score

    Xs = escalador.transform(X_prueba)
    pred = modelo.predict(Xs)
    prob = modelo.predict_proba(Xs)[:, 1]
    return {
        "precision": float(precision_score(y_prueba, pred)),
        "recall": float(recall_score(y_prueba, pred)),
        "f1": float(f1_score(y_prueba, pred)),
        "auc": float(roc_auc_score(y_prueba, prob)),
        "matriz_confusion": confusion_matrix(y_prueba, pred),
    }


def odds_ratios(modelo, columnas) -> pd.DataFrame:
    """Odds ratios = exp(coeficiente) sobre variables estandarizadas."""
    return pd.DataFrame(
        {
            "variable": columnas,
            "odds_ratio": np.exp(modelo.coef_[0]),
        }
    ).sort_values("odds_ratio", ascending=False)
