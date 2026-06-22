"""Regresion lineal OLS sobre el dataset de costos medicos."""
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor


def _matriz_diseno(df):
    columnas = [c for c in df.columns if c not in ("cargos", "costo_alto")]
    X = sm.add_constant(df[columnas].astype(float))
    return X, df["cargos"].astype(float)


def ajustar_ols(df):
    X, y = _matriz_diseno(df)
    return sm.OLS(y, X).fit()


def resumen_coeficientes(modelo) -> pd.DataFrame:
    res = pd.DataFrame({
        "coeficiente": modelo.params,
        "p_valor": modelo.pvalues,
        "ic_inf": modelo.conf_int()[0],
        "ic_sup": modelo.conf_int()[1],
    })
    return res


def vif(df) -> pd.DataFrame:
    X, _ = _matriz_diseno(df)
    X = X.drop(columns="const")
    valores = [variance_inflation_factor(X.values, i) for i in range(X.shape[1])]
    return pd.DataFrame({"variable": X.columns, "vif": valores})
