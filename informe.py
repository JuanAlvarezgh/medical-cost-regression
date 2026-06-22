"""Informe ejecutable del analisis de regresion sobre costos medicos."""
import os

from analisis.datos import cargar, preparar
from analisis.graficos import (
    grafico_coeficientes,
    grafico_curva_roc,
    grafico_diagnostico,
    grafico_matriz_confusion,
)
from analisis.lineal import ajustar_ols, resumen_coeficientes, vif
from analisis.logistica import ajustar_logistica, metricas, odds_ratios


def main():
    os.makedirs("docs/img", exist_ok=True)
    df = preparar(cargar())

    # -----------------------------------------------------------------------
    # REGRESION LINEAL OLS
    # -----------------------------------------------------------------------
    print("=" * 60)
    print("REGRESION LINEAL OLS")
    print("=" * 60)

    modelo_ols = ajustar_ols(df)
    print(f"R²:          {modelo_ols.rsquared:.4f}")
    print(f"R² ajustado: {modelo_ols.rsquared_adj:.4f}")

    resumen = resumen_coeficientes(modelo_ols)
    coefs_clave = ["fumador_yes", "edad", "imc"]
    print("\nCoeficientes clave:")
    for var in coefs_clave:
        if var in resumen.index:
            row = resumen.loc[var]
            print(
                f"  {var:<20s}  coef={row['coeficiente']:>10.2f}  "
                f"p={row['p_valor']:.4f}  IC=[{row['ic_inf']:.2f}, {row['ic_sup']:.2f}]"
            )

    print("\nInterpretacion:")
    print("  fumador_yes: fumar eleva el costo del seguro ~23.849 USD al año (todo lo demas constante).")  # noqa: E501
    print("  edad:        cada año adicional incrementa el costo en ~257 USD.")
    print("  imc:         cada unidad extra de IMC suma ~339 USD al costo.")

    tabla_vif = vif(df)
    print("\nVIF (factor de inflacion de varianza):")
    print(tabla_vif.to_string(index=False))

    # -----------------------------------------------------------------------
    # REGRESION LOGISTICA
    # -----------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("REGRESION LOGISTICA")
    print("=" * 60)

    modelo_log, escalador, X_prueba, y_prueba, columnas = ajustar_logistica(df)
    met = metricas(modelo_log, escalador, X_prueba, y_prueba)

    print(f"Precision: {met['precision']:.4f}")
    print(f"Recall:    {met['recall']:.4f}")
    print(f"F1:        {met['f1']:.4f}")
    print(f"AUC:       {met['auc']:.4f}")

    print("\nMatriz de confusion:")
    mat = met["matriz_confusion"]
    print(f"  VP={mat[1,1]}  FN={mat[1,0]}")
    print(f"  FP={mat[0,1]}  VN={mat[0,0]}")
    print("  (filas=real, columnas=prediccion; 0=normal, 1=alto)")

    or_df = odds_ratios(modelo_log, columnas)
    print("\nOdds ratios principales (top 5):")
    print(or_df.head(5).to_string(index=False))

    # -----------------------------------------------------------------------
    # GRAFICOS
    # -----------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("GENERANDO GRAFICOS...")
    print("=" * 60)

    grafico_coeficientes(resumen, "docs/img/coeficientes_ols.png")
    print("  docs/img/coeficientes_ols.png")

    grafico_diagnostico(modelo_ols, "docs/img/diagnostico_residuos.png")
    print("  docs/img/diagnostico_residuos.png")

    grafico_matriz_confusion(mat, "docs/img/matriz_confusion.png")
    print("  docs/img/matriz_confusion.png")

    grafico_curva_roc(modelo_log, escalador, X_prueba, y_prueba, "docs/img/curva_roc.png")
    print("  docs/img/curva_roc.png")

    print("\nListo.")


if __name__ == "__main__":
    main()
