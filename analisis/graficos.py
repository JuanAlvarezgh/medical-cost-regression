"""Graficos para el analisis de regresion sobre costos medicos."""
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.stats as stats

matplotlib.use("Agg")


def grafico_coeficientes(resumen_df: pd.DataFrame, ruta: str) -> None:
    """Barras horizontales de los coeficientes OLS con intervalos de confianza.

    Excluye la constante del grafico.
    """
    df = resumen_df.drop(index="const", errors="ignore").copy()
    fig, ax = plt.subplots(figsize=(10, 6))

    y_pos = np.arange(len(df))
    errores_inf = df["coeficiente"] - df["ic_inf"]
    errores_sup = df["ic_sup"] - df["coeficiente"]
    xerr = [errores_inf.values, errores_sup.values]

    colores = ["steelblue" if v >= 0 else "tomato" for v in df["coeficiente"]]
    ax.barh(y_pos, df["coeficiente"], xerr=xerr, color=colores, capsize=4, alpha=0.85)
    ax.axvline(0, color="black", linewidth=0.8, linestyle="--")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(df.index)
    ax.set_xlabel("Coeficiente estimado (USD)")
    ax.set_title("Efecto de cada variable sobre el costo del seguro")
    fig.tight_layout()
    fig.savefig(ruta, dpi=150)
    plt.close(fig)


def grafico_diagnostico(modelo_ols, ruta: str) -> None:
    """Dos paneles: residuos vs. ajustados y QQ-plot de los residuos."""
    residuos = modelo_ols.resid
    ajustados = modelo_ols.fittedvalues

    fig, ejes = plt.subplots(1, 2, figsize=(12, 5))

    # Panel a: residuos vs. valores ajustados
    ejes[0].scatter(ajustados, residuos, alpha=0.4, s=15, color="steelblue")
    ejes[0].axhline(0, color="red", linewidth=1.0, linestyle="--")
    ejes[0].set_xlabel("Valores ajustados (USD)")
    ejes[0].set_ylabel("Residuos (USD)")
    ejes[0].set_title("Residuos vs. valores ajustados")

    # Panel b: QQ-plot
    (osm, osr), (pendiente, intercepto, r) = stats.probplot(residuos, dist="norm")
    ejes[1].scatter(osm, osr, alpha=0.4, s=15, color="steelblue")
    linea_x = np.array([min(osm), max(osm)])
    ejes[1].plot(linea_x, pendiente * linea_x + intercepto, color="red", linewidth=1.0)
    ejes[1].set_xlabel("Cuantiles teóricos")
    ejes[1].set_ylabel("Cuantiles observados")
    ejes[1].set_title("QQ-plot de los residuos")

    fig.suptitle("Diagnóstico de residuos del modelo lineal", fontsize=13)
    fig.tight_layout()
    fig.savefig(ruta, dpi=150)
    plt.close(fig)


def grafico_matriz_confusion(matriz, ruta: str) -> None:
    """Heatmap 2x2 de la matriz de confusion con conteos anotados."""
    clases = ["Costo normal", "Costo alto"]
    fig, ax = plt.subplots(figsize=(6, 5))

    im = ax.imshow(matriz, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax)

    umbral = matriz.max() / 2.0
    for i in range(2):
        for j in range(2):
            color = "white" if matriz[i, j] > umbral else "black"
            ax.text(j, i, str(matriz[i, j]), ha="center", va="center", color=color, fontsize=14)

    ax.set_xticks([0, 1])
    ax.set_xticklabels(clases)
    ax.set_yticks([0, 1])
    ax.set_yticklabels(clases)
    ax.set_xlabel("Predicción")
    ax.set_ylabel("Real")
    ax.set_title("Matriz de confusión (clasificación de costo alto)")
    fig.tight_layout()
    fig.savefig(ruta, dpi=150)
    plt.close(fig)


def grafico_curva_roc(modelo, escalador, X_prueba, y_prueba, ruta: str) -> None:
    """Curva ROC con AUC en la leyenda y diagonal de referencia."""
    from sklearn.metrics import roc_auc_score, roc_curve

    prob = modelo.predict_proba(escalador.transform(X_prueba))[:, 1]
    fpr, tpr, _ = roc_curve(y_prueba, prob)
    auc = roc_auc_score(y_prueba, prob)

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(fpr, tpr, color="steelblue", linewidth=2, label=f"AUC = {auc:.3f}")
    ax.plot(
        [0, 1], [0, 1], color="gray", linewidth=1.0, linestyle="--", label="Referencia aleatoria"
    )
    ax.set_xlabel("Tasa de falsos positivos")
    ax.set_ylabel("Tasa de verdaderos positivos")
    ax.set_title("Curva ROC de la regresión logística")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(ruta, dpi=150)
    plt.close(fig)
