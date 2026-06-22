"""Tests para analisis.logistica: regresion logistica sobre costos medicos."""
import pytest

from analisis.datos import cargar, preparar
from analisis.logistica import ajustar_logistica, metricas, odds_ratios


@pytest.fixture(scope="module")
def resultado_logistica():
    """Ajuste completo de la logistica sobre el dataset real."""
    df = preparar(cargar())
    modelo, escalador, X_prueba, y_prueba, columnas = ajustar_logistica(df)
    met = metricas(modelo, escalador, X_prueba, y_prueba)
    or_df = odds_ratios(modelo, columnas)
    return met, or_df, columnas


def test_metricas_auc_mayor_que_punto5(resultado_logistica):
    """El AUC debe ser mayor que 0,5 (mejor que azar)."""
    met, _, _ = resultado_logistica
    assert 0.5 < met["auc"] <= 1.0, f"AUC obtenido: {met['auc']:.4f}"


def test_metricas_precision_en_rango_valido(resultado_logistica):
    """La precision debe estar en [0, 1]."""
    met, _, _ = resultado_logistica
    assert 0.0 <= met["precision"] <= 1.0


def test_metricas_recall_en_rango_valido(resultado_logistica):
    """El recall debe estar en [0, 1]."""
    met, _, _ = resultado_logistica
    assert 0.0 <= met["recall"] <= 1.0


def test_metricas_f1_en_rango_valido(resultado_logistica):
    """El F1 debe estar en [0, 1]."""
    met, _, _ = resultado_logistica
    assert 0.0 <= met["f1"] <= 1.0


def test_matriz_confusion_es_2x2(resultado_logistica):
    """La matriz de confusion debe ser de dimension 2x2."""
    met, _, _ = resultado_logistica
    mat = met["matriz_confusion"]
    assert mat.shape == (2, 2), f"Forma obtenida: {mat.shape}"


def test_odds_ratios_una_fila_por_variable(resultado_logistica):
    """odds_ratios() debe devolver una fila por cada variable predictora."""
    met, or_df, columnas = resultado_logistica
    assert len(or_df) == len(columnas)


def test_odds_ratio_fumador_alto(resultado_logistica):
    """El odds ratio de fumador_yes debe ser mayor que 1 (fumar aumenta la probabilidad de costo alto)."""  # noqa: E501
    _, or_df, _ = resultado_logistica
    assert "fumador_yes" in or_df["variable"].values, "fumador_yes no aparece en odds_ratios"
    or_fumador = or_df.loc[or_df["variable"] == "fumador_yes", "odds_ratio"].values[0]
    assert or_fumador > 1.0, f"Odds ratio fumador_yes: {or_fumador:.4f}"
