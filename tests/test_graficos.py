"""Tests para analisis.graficos: generacion de graficos PNG."""
import numpy as np
import pytest

from analisis.datos import cargar, preparar
from analisis.graficos import (
    grafico_coeficientes,
    grafico_curva_roc,
    grafico_diagnostico,
    grafico_matriz_confusion,
)
from analisis.lineal import ajustar_ols, resumen_coeficientes
from analisis.logistica import ajustar_logistica


@pytest.fixture(scope="module")
def datos_ols():
    """Modelo OLS y resumen de coeficientes sobre el dataset real."""
    df = preparar(cargar())
    modelo = ajustar_ols(df)
    return modelo, resumen_coeficientes(modelo)


@pytest.fixture(scope="module")
def datos_logistica():
    """Resultado del ajuste logistico sobre el dataset real."""
    df = preparar(cargar())
    return ajustar_logistica(df)


def test_grafico_coeficientes_crea_png(tmp_path, datos_ols):
    """grafico_coeficientes() debe crear un archivo PNG no vacio."""
    _, resumen = datos_ols
    ruta = str(tmp_path / "coef.png")
    grafico_coeficientes(resumen, ruta)
    assert (tmp_path / "coef.png").exists()
    assert (tmp_path / "coef.png").stat().st_size > 1000


def test_grafico_diagnostico_crea_png(tmp_path, datos_ols):
    """grafico_diagnostico() debe crear un archivo PNG no vacio."""
    modelo, _ = datos_ols
    ruta = str(tmp_path / "diag.png")
    grafico_diagnostico(modelo, ruta)
    assert (tmp_path / "diag.png").exists()
    assert (tmp_path / "diag.png").stat().st_size > 1000


def test_grafico_matriz_confusion_crea_png(tmp_path):
    """grafico_matriz_confusion() debe crear un archivo PNG no vacio."""
    matriz = np.array([[50, 5], [8, 60]])
    ruta = str(tmp_path / "matriz.png")
    grafico_matriz_confusion(matriz, ruta)
    assert (tmp_path / "matriz.png").exists()
    assert (tmp_path / "matriz.png").stat().st_size > 1000


def test_grafico_curva_roc_crea_png(tmp_path, datos_logistica):
    """grafico_curva_roc() debe crear un archivo PNG no vacio."""
    modelo, escalador, X_prueba, y_prueba, _ = datos_logistica
    ruta = str(tmp_path / "roc.png")
    grafico_curva_roc(modelo, escalador, X_prueba, y_prueba, ruta)
    assert (tmp_path / "roc.png").exists()
    assert (tmp_path / "roc.png").stat().st_size > 1000
