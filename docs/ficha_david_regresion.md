# Atlas AI · Ridge v1 · Issue #19

David Hernández Nieto · Samsung Innovation Campus

## Fuente y alcance

El [dataset sintético de Amay Mishra en Kaggle](https://www.kaggle.com/datasets/amaymishra11/student-placement-and-salary-dataset-skills-based)
contiene 9,000 estudiantes. El [EDA del Issue #18](../notebooks/03_eda_david_salary.ipynb)
conservó a los 7,702 con empleo y mantuvo los seis salarios atípicos detectados.
Se verificó que las 14 columnas del [CSV procesado](../data/processed/salary_skills_clean.csv)
coinciden fila por fila con esas columnas del original filtrado por `placed == 1`.

Se estima el salario anual **condicionado a obtener empleo**. Una unidad de LPA
equivale a 100,000 rupias indias al año. El modelo no estima la probabilidad de
contratación ni los ingresos esperados de toda la población estudiantil.

## Método

El módulo exige 7,702 filas, el esquema exacto, tipos compatibles y ausencia de
nulos y números no finitos. Selecciona explícitamente 13 predictoras.

- `StandardScaler` estandariza `cgpa`, `coding_score`, `communication_score`,
  `aptitude_score`, `python_skill`, `dsa_skill`, `ml_skill`, `web_dev_skill`,
  `internships`, `projects` y `backlogs`.
- `OneHotEncoder(handle_unknown="ignore")` codifica `branch` y `college_tier`.
  Aunque el nivel institucional se almacena como entero, se trata como categoría.
  Una categoría desconocida genera ceros en el bloque correspondiente.

### Validación de entradas

La misma función valida el CSV antes de dividirlo y cada perfil antes de predecir.
Los errores de valor identifican en español el campo afectado.

| Campos | Regla |
|---|---|
| `python_skill`, `dsa_skill`, `ml_skill`, `web_dev_skill` | Enteros 0 o 1 |
| `internships`, `projects`, `backlogs` | Enteros mayores o iguales a cero |
| `cgpa` | De 0 a 10 inclusive, según la escala sobre 10 indicada en el EDA |
| `coding_score`, `communication_score`, `aptitude_score` | Números finitos. El repositorio no documenta límites para estas puntuaciones |
| `branch`, `college_tier` | Texto no vacío y entero, respectivamente. Se aceptan categorías nuevas |
| `salary_lpa` | Número finito, solo como objetivo en el CSV |

Se rechazan nulos, NaN e infinitos. Los extremos observados en la muestra
no se usan para inferir límites de puntuación.

### Exclusiones

| Variable | Motivo |
|---|---|
| `student_id` | Identificador individual |
| `placed` | Resultado usado para delimitar la población |
| `company_type`, `job_role` | Información posterior a la contratación |
| `skill_score` | Suma exacta de las cuatro habilidades, comprobada en el original |
| `resume_score` | Cálculo y disponibilidad previa sin confirmar |
| `salary_lpa` | Objetivo exclusivo de la regresión |

Se divide una sola vez con `train_test_split(test_size=0.2, random_state=42)`.
El `Pipeline` ajusta el `ColumnTransformer` y Ridge con las 6,161 filas de
entrenamiento. Se fijó `alpha=1.0` de antemano. El baseline
`DummyRegressor(strategy="median")` aprende la mediana de esos mismos salarios.
Ambos se evalúan sobre las mismas 1,541 filas de prueba.

## Resultados y conclusiones

| Modelo | RMSE (LPA) | MAE (LPA) | R² |
|---|---:|---:|---:|
| Mediana | 16.683721 | 14.195607 | -0.003212 |
| Ridge | 12.491915 | 10.087820 | 0.437574 |

Ridge reduce el error absoluto medio en 4.11 LPA y el RMSE en 4.19 LPA.
Explica aproximadamente el 43.8 % de la variación salarial de prueba.
El error absoluto medio restante de 10.09 LPA limita la precisión individual.

El EDA examinó todos los datos antes de la partición, incluidas las correlaciones
con el salario. Por ello, la prueba no es completamente independiente de la
exploración previa. No se usó para ajustar hiperparámetros. Para futuras versiones,
conviene validar dentro del entrenamiento y reservar datos nuevos para la evaluación
final. Los resultados sintéticos no acreditan validez en el mercado laboral real
ni efectos causales de las habilidades.

## Reproducción

Desde la raíz, con el entorno existente (pandas 3.1.2 y scikit-learn 1.10.0 en
esta ejecución), ejecutar el módulo sin necesidad de correr el notebook.

```bash
.venv/bin/python -B src/models/david_salary_model.py
```

Ejemplo reutilizable con el perfil ficticio definido en el [módulo](../src/models/david_salary_model.py).

```python
import pandas as pd
from src.models.david_salary_model import DATA, EXAMPLE, train, evaluate, predict_salary

models, x_test, y_test = train(pd.read_csv(DATA))
print(evaluate(models["Ridge"], x_test, y_test))
print(round(predict_salary(models["Ridge"], EXAMPLE), 4))  # 79.3943 LPA
```

Se comprobó que el escalador y la mediana coinciden con estadísticas de entrenamiento.
Al alterar únicamente salarios, categorías y promedio académico de prueba y repetir
el ajuste, ambos modelos conservaron sus predicciones sobre los perfiles originales.
También se verificaron categorías inéditas y el rechazo de esquemas incorrectos,
tipos inválidos, nulos, infinitos y las siete variables prohibidas en perfiles.

Tras reforzar la validación se probaron en memoria 6 perfiles válidos
(incluidos los extremos de la escala académica y categorías desconocidas),
66 perfiles inválidos y 5 variantes inválidas del CSV de entrenamiento.
Todos dieron el resultado esperado. Las seis métricas coincidieron con las
originales con tolerancia absoluta de `1e-12`.
