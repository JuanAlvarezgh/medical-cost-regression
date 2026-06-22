"""Tests para analisis.lineal: regresion OLS sobre costos medicos."""
import pandas as pd
import pytest

from analisis.datos import cargar, preparar
from analisis.lineal import ajustar_ols, resumen_coeficientes, vif


@pytest.fixture(scope="module")
def df_preparado():
    """Dataset completo cargado y preparado para los tests de regresion."""
    return preparar(cargar())


def test_ajustar_ols_devuelve_modelo(df_preparado):
    """ajustar_ols() debe devolver un modelo statsmodels ajustado."""
    modelo = ajustar_ols(df_preparado)
    assert hasattr(modelo, "rsquared")
    assert hasattr(modelo, "params")


def test_ajustar_ols_r2_mayor_que_07(df_preparado):
    """El R² del modelo OLS debe superar 0,7 con este dataset."""
    modelo = ajustar_ols(df_preparado)
    assert modelo.rsquared > 0.7, f"R² obtenido: {modelo.rsquared:.4f}"


def test_resumen_coeficientes_devuelve_dataframe(df_preparado):
    """resumen_coeficientes() debe devolver un DataFrame con las columnas esperadas."""
    modelo = ajustar_ols(df_preparado)
    res = resumen_coeficientes(modelo)
    assert isinstance(res, pd.DataFrame)
    columnas_requeridas = {"coeficiente", "p_valor", "ic_inf", "ic_sup"}
    assert columnas_requeridas.issubset(set(res.columns))


def test_fumador_yes_coeficiente_grande_positivo(df_preparado):
    """El coeficiente de fumador_yes debe ser mayor que 10000 (fumar encarece el seguro)."""
    modelo = ajustar_ols(df_preparado)
    res = resumen_coeficientes(modelo)
    assert "fumador_yes" in res.index, "fumador_yes no aparece en los coeficientes"
    coef = res.loc["fumador_yes", "coeficiente"]
    assert coef > 10000, f"Coeficiente fumador_yes: {coef:.2f}"


def test_fumador_yes_p_valor_significativo(df_preparado):
    """El p-valor de fumador_yes debe ser menor que 0,05."""
    modelo = ajustar_ols(df_preparado)
    res = resumen_coeficientes(modelo)
    p = res.loc["fumador_yes", "p_valor"]
    assert p < 0.05, f"p-valor fumador_yes: {p}"


def test_vif_devuelve_dataframe_con_columnas(df_preparado):
    """vif() debe devolver un DataFrame con columnas 'variable' y 'vif'."""
    resultado = vif(df_preparado)
    assert isinstance(resultado, pd.DataFrame)
    assert "variable" in resultado.columns
    assert "vif" in resultado.columns


def test_vif_una_fila_por_variable(df_preparado):
    """vif() debe devolver exactamente una fila por cada variable predictora."""
    resultado = vif(df_preparado)
    # numero de predictoras = columnas del df menos cargos y costo_alto
    n_vars = len([c for c in df_preparado.columns if c not in ("cargos", "costo_alto")])
    assert len(resultado) == n_vars


def test_vif_valores_finitos(df_preparado):
    """Todos los valores de VIF deben ser finitos (sin inf ni NaN)."""
    resultado = vif(df_preparado)
    assert resultado["vif"].notna().all()
    assert (resultado["vif"] != float("inf")).all()
