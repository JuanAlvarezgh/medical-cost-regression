"""Tests para analisis.datos: carga y preparacion del dataset de costos medicos."""
import pandas as pd

from analisis.datos import cargar, preparar


def test_cargar_renombra_columnas_a_espanol():
    """cargar() debe renombrar todas las columnas al español."""
    df = cargar()
    columnas_esperadas = {"edad", "sexo", "imc", "hijos", "fumador", "region", "cargos"}
    assert columnas_esperadas == set(df.columns)


def test_cargar_devuelve_dataframe_con_filas():
    """cargar() debe devolver un DataFrame con al menos una fila."""
    df = cargar()
    assert isinstance(df, pd.DataFrame)
    assert len(df) > 0


def test_preparar_crea_columna_costo_alto_binaria():
    """preparar() debe crear la columna costo_alto con valores 0 y 1."""
    df = preparar(cargar())
    assert "costo_alto" in df.columns
    assert set(df["costo_alto"].unique()).issubset({0, 1})


def test_preparar_costo_alto_aproximadamente_mitad():
    """costo_alto debe ser ~50% porque se calcula sobre la mediana."""
    df = preparar(cargar())
    proporcion = df["costo_alto"].mean()
    assert 0.45 <= proporcion <= 0.55


def test_preparar_genera_dummy_sexo_male():
    """preparar() debe codificar sexo con dummy sexo_male."""
    df = preparar(cargar())
    assert "sexo_male" in df.columns
    assert set(df["sexo_male"].unique()).issubset({0, 1})


def test_preparar_genera_dummy_fumador_yes():
    """preparar() debe codificar fumador con dummy fumador_yes."""
    df = preparar(cargar())
    assert "fumador_yes" in df.columns
    assert set(df["fumador_yes"].unique()).issubset({0, 1})


def test_preparar_genera_dummies_region():
    """preparar() debe codificar region con al menos una columna dummy region_*."""
    df = preparar(cargar())
    columnas_region = [c for c in df.columns if c.startswith("region_")]
    assert len(columnas_region) >= 1


def test_preparar_no_deja_nulos():
    """preparar() no debe dejar valores nulos en ninguna columna."""
    df = preparar(cargar())
    assert df.isnull().sum().sum() == 0


def test_preparar_no_modifica_df_original():
    """preparar() debe devolver una copia y no modificar el DataFrame original."""
    df_original = cargar()
    columnas_originales = set(df_original.columns)
    preparar(df_original)
    assert set(df_original.columns) == columnas_originales
