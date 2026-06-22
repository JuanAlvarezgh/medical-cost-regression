"""Carga y preparacion del Medical Cost Personal Dataset."""
import pandas as pd

COLUMNAS_ES = {
    "age": "edad",
    "sex": "sexo",
    "bmi": "imc",
    "children": "hijos",
    "smoker": "fumador",
    "region": "region",
    "charges": "cargos",
}


def cargar(ruta="datos/costos.csv") -> pd.DataFrame:
    return pd.read_csv(ruta).rename(columns=COLUMNAS_ES)


def preparar(df: pd.DataFrame) -> pd.DataFrame:
    """Codifica categoricas con dummies y agrega la variable binaria costo_alto."""
    df = df.copy()
    df["costo_alto"] = (df["cargos"] > df["cargos"].median()).astype(int)
    categoricas = ["sexo", "fumador", "region"]
    df = pd.get_dummies(df, columns=categoricas, drop_first=True, dtype=int)
    return df
