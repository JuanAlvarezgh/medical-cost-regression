# medical-cost-regression

Análisis de regresión e inferencia estadística sobre costos médicos de seguros de salud.

<div align="center">

![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-2.2-150458?style=flat-square&logo=pandas&logoColor=white)
![statsmodels](https://img.shields.io/badge/statsmodels-0.14-4B8BBE?style=flat-square)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.5-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)
![matplotlib](https://img.shields.io/badge/matplotlib-3.9-11557C?style=flat-square)
![pytest](https://img.shields.io/badge/pytest-28%20tests-0A9EDC?style=flat-square&logo=pytest&logoColor=white)

</div>

---

## Resumen

Este proyecto aplica regresión lineal múltiple (OLS) y regresión logística sobre el Medical Cost Personal Dataset para responder dos preguntas concretas: qué factores determinan el costo de un seguro de salud y cuánto pesa cada uno, y si es posible clasificar automáticamente a un asegurado como de costo alto.

El análisis incluye diagnóstico de supuestos estadísticos (heterocedasticidad, multicolinealidad, normalidad de residuos), interpretación de coeficientes y p-valores, métricas de clasificación completas y visualizaciones para comunicar los hallazgos.

---

## Preguntas de negocio

- ¿Qué factores explican el costo del seguro y cuánto pesa cada uno sobre el cargo anual?
- ¿Es posible clasificar a un asegurado como de costo alto a partir de sus características?

---

## Datos

**Medical Cost Personal Dataset** — 1.338 asegurados con las siguientes variables:

| Variable | Tipo | Descripción |
|---|---|---|
| `age` | numérica | Edad del asegurado en años |
| `sex` | categórica | Sexo (male / female) |
| `bmi` | numérica | Índice de masa corporal |
| `children` | numérica | Número de hijos cubiertos |
| `smoker` | categórica | Fumador (yes / no) |
| `region` | categórica | Región de residencia en EE. UU. |
| `charges` | numérica | Cargo anual del seguro en USD |

Fuente pública: [stedy/Machine-Learning-with-R-datasets](https://github.com/stedy/Machine-Learning-with-R-datasets).

El archivo `datos/costos.csv` está incluido en el repositorio. También puede descargarse con:

```bash
python descargar_datos.py
```

---

## Metodología

### Regresión lineal múltiple (OLS)

Se ajustó un modelo de mínimos cuadrados ordinarios para explicar y predecir el cargo del seguro (`charges`) en función de todas las variables disponibles. Las variables categóricas (`sex`, `smoker`, `region`) se codificaron mediante variables indicadoras (dummies) con eliminación de una categoría de referencia para evitar colinealidad perfecta.

Se analizaron:

- Coeficientes estimados, errores estándar y p-valores para cada variable.
- Bondad de ajuste: R² y R² ajustado.
- Multicolinealidad mediante el Factor de Inflación de la Varianza (VIF).
- Diagnóstico de residuos: gráfico de residuos vs. valores ajustados y QQ-plot para evaluar homocedasticidad y normalidad.

### Regresión logística

Se construyó una variable binaria `costo_alto` que toma el valor 1 cuando el cargo del asegurado supera la mediana del conjunto. Se ajustó un modelo de regresión logística con partición 80/20 (entrenamiento/prueba) y se reportaron:

- Métricas de clasificación: precisión, recall, F1 y AUC.
- Odds ratios estandarizados para identificar los factores con mayor impacto en la probabilidad de costo alto.
- Matriz de confusión sobre el conjunto de prueba.
- Curva ROC con área bajo la curva.

---

## Resultados

### Regresión lineal — OLS

**R² = 0,751 · R² ajustado = 0,749**

El modelo explica el 75,1 % de la variabilidad en el cargo del seguro. Los tres predictores con mayor peso estadístico y práctico son:

| Variable | Coeficiente | p-valor | Interpretación |
|---|---|---|---|
| fumador (sí) | +23.848,53 | ≈ 0 | Fumar eleva el costo ~23.849 USD/año respecto a no fumar |
| edad | +256,86 | ≈ 0 | Cada año adicional suma ~257 USD al cargo |
| IMC | +339,19 | ≈ 0 | Cada unidad de IMC suma ~339 USD al cargo |

El resto de variables (sexo, número de hijos, región) presentan coeficientes menores y, en varios casos, p-valores superiores a 0,05. El VIF de todas las variables se mantuvo por debajo de ~11, lo que descarta multicolinealidad grave.

**Coeficientes OLS por variable**

![Coeficientes OLS](docs/img/coeficientes_ols.png)

El gráfico muestra el peso de cada variable sobre el cargo anual. El tabaquismo domina con un margen amplio; edad e IMC siguen con una magnitud mucho menor pero igualmente significativa.

**Diagnóstico de residuos**

![Diagnóstico de residuos](docs/img/diagnostico_residuos.png)

El gráfico de residuos vs. valores ajustados revela un patrón en abanico: los residuos crecen con el valor ajustado, señal de heterocedasticidad. Esto está asociado principalmente al efecto de fumar, que genera un subgrupo de asegurados con cargos muy elevados y residuos de mayor magnitud. El QQ-plot confirma que la distribución de los residuos se aleja de la normalidad en las colas. Ambos patrones son esperables dado que el dataset mezcla poblaciones con comportamientos de costo muy distintos.

---

### Regresión logística — clasificación de costo alto

| Métrica | Valor |
|---|---|
| Precisión | 0,905 |
| Recall | 0,916 |
| F1 | 0,911 |
| AUC | 0,944 |

**Matriz de confusión (conjunto de prueba)**

| | Predicho: no alto | Predicho: alto |
|---|---|---|
| Real: no alto | 152 (VN) | 16 (FP) |
| Real: alto | 14 (FN) | 153 (VP) |

El modelo clasifica correctamente a 305 de 335 asegurados del conjunto de prueba. Solo 30 casos son errores (16 falsos positivos, 14 falsos negativos).

**Odds ratios estandarizados principales:** fumador = **23,3** · edad = **9,6**

Fumar multiplica por 23 la probabilidad de ser asegurado de costo alto; la edad estandarizada la multiplica por casi 10. Ambos factores son, con diferencia, los más determinantes.

**Matriz de confusión**

![Matriz de confusión](docs/img/matriz_confusion.png)

El gráfico muestra la distribución de aciertos y errores. La diagonal principal concentra la gran mayoría de los casos, lo que refleja un clasificador robusto.

**Curva ROC**

![Curva ROC](docs/img/curva_roc.png)

El AUC de 0,944 indica una capacidad de discriminación muy alta: el modelo separa correctamente a los asegurados de costo alto del resto en el 94,4 % de los pares posibles.

---

## Conclusiones

El tabaquismo es el factor dominante en el costo del seguro de salud, tanto en magnitud del coeficiente (regresión lineal) como en odds ratio (regresión logística). La edad y el IMC son predictores secundarios relevantes y estadísticamente significativos. El resto de variables explican una parte marginal de la variación.

El modelo de clasificación logística alcanza métricas sólidas (F1 = 0,911, AUC = 0,944) y puede distinguir con alta fiabilidad a los asegurados de costo alto a partir de características básicas.

**Limitaciones:**

- El dataset es pequeño (1.338 registros) y no proviene de un muestreo probabilístico, lo que limita la generalización.
- La heterocedasticidad detectada sugiere que el modelo lineal podría beneficiarse de una transformación de la variable respuesta (por ejemplo, logarítmica) o de métodos robustos a la varianza no constante.
- La relación entre fumador y costo presenta una posible no linealidad (interacción con IMC) que el modelo actual no captura.

---

## Cómo reproducirlo

```bash
# 1. Crear entorno virtual e instalar dependencias
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt

# 2. (Opcional) Descargar los datos
python descargar_datos.py

# 3. Ejecutar el análisis completo y generar gráficos
python informe.py

# 4. Ejecutar los tests
pytest tests -v
```

---

## Estructura

```
medical-cost-regression/
├── analisis/
│   ├── datos.py          # carga y preparación del dataset
│   ├── lineal.py         # regresión lineal OLS
│   ├── logistica.py      # regresión logística
│   └── graficos.py       # generación de visualizaciones
├── tests/                # 28 tests (pytest)
├── datos/
│   └── costos.csv        # dataset versionado
├── docs/
│   └── img/              # gráficos generados por informe.py
├── informe.py            # script principal de análisis
├── descargar_datos.py    # descarga del dataset original
├── pyproject.toml
├── requirements.txt
└── requirements-dev.txt
```

---

## Licencia

MIT — ver [LICENSE](LICENSE).

---

## Contacto

[![LinkedIn](https://img.shields.io/badge/LinkedIn-0A66C2?style=for-the-badge&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/juanalvarezgh)
[![Gmail](https://img.shields.io/badge/Gmail-EA4335?style=for-the-badge&logo=gmail&logoColor=white)](mailto:juanalvarezghcode@gmail.com)
[![GitHub](https://img.shields.io/badge/GitHub-181717?style=for-the-badge&logo=github&logoColor=white)](https://github.com/JuanAlvarezgh)
