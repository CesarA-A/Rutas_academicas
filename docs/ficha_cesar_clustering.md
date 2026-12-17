# Ficha Técnica: Modelo de Clustering de Arquetipos RIASEC (K-Means v1)

- **Responsable:** César (@CesarA-A)
- **Módulo:** Agrupamiento (Atlas AI) · Semana S2
- **Archivo del modelo:** `src/models/cesar_clustering_model.py`
- **Artefacto serializado:** `models_saved/kmeans_archetypes.joblib`
- **Suite de pruebas:** `tests/test_cesar_clustering.py`
- **Dataset:** `data/processed/onet_clean.csv` ($N = 923$ ocupaciones O\*NET)
- **Variables (Features):** `Realistic`, `Investigative`, `Artistic`, `Social`, `Enterprising`, `Conventional` (estandarizadas mediante `StandardScaler`)
- **Semilla aleatoria (`random_state`):** `42`

---

## 1. Evaluación de Hiperparámetro $K \in \{3..8\}$

Se evaluaron modelos K-Means con inicialización `k-means++` (`n_init="auto"`) y semilla fija `42` sobre las 6 dimensiones RIASEC previamente escaladas:

|   K   | Inercia (WCSS) | Silhouette Score | Índice Davies-Bouldin |
| :---: | :------------: | :--------------: | :-------------------: |
|   3   |    2880.97     |      0.3430      |        1.1739         |
|   4   |    2340.23     |      0.3296      |        1.1572         |
|   5   |    2122.81     |      0.3119      |        1.2625         |
| **6** |  **1772.72**   |    **0.3353**    |      **1.1451**       |
|   7   |    1641.38     |      0.3179      |        1.1359         |
|   8   |    1505.29     |      0.2968      |        1.2044         |

![Método del Codo K-Means](img/onet_codo_kmeans.png)

---

## 2. Justificación de Selección: $K = 6$

Se selecciona **$K = 6$** como configuración base para la versión v1 por tres criterios convergentes:

1. **Punto de inflexión en el Método del Codo:** Entre $K=5$ y $K=6$ se registra el último descenso pronunciado en la inercia ($\Delta\text{WCSS} = -350.09$). A partir de $K=7$, la reducción marginal cae drásticamente ($\Delta\text{WCSS} = -131.34$), mostrando rendimientos decrecientes.
2. **Cohesión y separación (Silhouette y Davies-Bouldin):** $K=6$ alcanza un **Silhouette base de `0.3353`** (el segundo más alto del barrido, superando ampliamente a $K=4, 5, 7$ y $8$ y quedando a solo $0.0077$ de $K=3$) acompañado de un índice Davies-Bouldin competitivo (`1.1451`, donde menor valor indica mejor separación).
3. **Alineación con el marco vocacional RIASEC:** Un espacio de 6 clústeres permite representar los 6 ejes de Holland sin colapsar perfiles distintos (como ocurre con $K=3$), ofreciendo arquetipos accionables para personalizar rutas en Atlas AI.

---

## 3. Caracterización de los 6 Arquetipos (Centroides en Escala Original)

| Clúster | Arquetipo Asignado                                                       | Ocupaciones ($n$) |    R     |    I     |    A     |    S     |    E     |    C     |
| :-----: | :----------------------------------------------------------------------- | :---------------: | :------: | :------: | :------: | :------: | :------: | :------: |
|  **0**  | Creadores y Diseñadores Digitales _(Artístico)_                          |        42         |   3.52   |   2.53   | **5.74** |   2.90   |   3.52   |   3.34   |
|  **1**  | Supervisores Operativos y de Gestión Administrativa _(Convencional)_     |        107        |   2.75   |   2.53   |   1.21   |   2.69   |   3.61   | **6.32** |
|  **2**  | Líderes Corporativos, Negocios y Gestión _(Emprendedor-Convencional)_    |        142        |   2.87   |   2.50   |   1.72   |   3.47   | **5.63** | **4.92** |
|  **3**  | Científicos Aplicados y Especialistas Técnicos _(Investigador-Realista)_ |        174        | **4.97** | **5.51** |   1.86   |   2.23   |   2.21   |   4.85   |
|  **4**  | Ingenieros Prácticos y Tecnólogos Operativos _(Realista)_                |        303        | **6.61** |   2.28   |   1.43   |   1.63   |   1.62   |   4.15   |
|  **5**  | Educadores, Salud y Bienestar Humano _(Social-Investigador)_             |        155        |   3.25   | **4.65** |   2.67   | **6.02** |   2.55   |   3.63   |

---

## 4. Validación Funcional y Comportamiento en Casos Borde

Se ejecutaron pruebas automatizadas (`tests/test_cesar_clustering.py`) sobre el artefacto serializado (`models_saved/kmeans_archetypes.joblib`) evaluando 6 perfiles vocacionales dominantes y 2 perfiles planos de varianza nula:

| Caso de Prueba           | Vector RIASEC `(R, I, A, S, E, C)` | Clúster Predicho | Arquetipo Resultante                                                     |  Estado  |
| :----------------------- | :--------------------------------: | :--------------: | :----------------------------------------------------------------------- | :------: |
| **1. Artístico puro**    |  `(1.5, 2.0, 6.8, 2.5, 2.0, 1.5)`  |       `0`        | Creadores y Diseñadores Digitales _(Artístico)_                          | Aprobado |
| **2. Convencional puro** |  `(2.0, 2.0, 1.0, 2.0, 3.0, 6.8)`  |       `1`        | Supervisores Operativos y de Gestión Administrativa _(Convencional)_     | Aprobado |
| **3. Emprendedor**       |  `(2.0, 2.0, 2.0, 4.0, 6.5, 5.0)`  |       `2`        | Líderes Corporativos, Negocios y Gestión _(Emprendedor-Convencional)_    | Aprobado |
| **4. Investigador**      |  `(4.5, 6.8, 2.0, 2.0, 1.5, 3.5)`  |       `3`        | Científicos Aplicados y Especialistas Técnicos _(Investigador-Realista)_ | Aprobado |
| **5. Realista puro**     |  `(6.8, 2.5, 1.0, 1.5, 1.5, 3.5)`  |       `4`        | Ingenieros Prácticos y Tecnólogos Operativos _(Realista)_                | Aprobado |
| **6. Social puro**       |  `(2.0, 4.5, 2.5, 6.8, 2.5, 2.5)`  |       `5`        | Educadores, Salud y Bienestar Humano _(Social-Investigador)_             | Aprobado |
| **7. Borde: Neutro**     |  `(3.5, 3.5, 3.5, 3.5, 3.5, 3.5)`  |       `5`        | Educadores, Salud y Bienestar Humano _(Social-Investigador)_             | Aprobado |
| **8. Borde: Mínimos**    |  `(1.0, 1.0, 1.0, 1.0, 1.0, 1.0)`  |       `4`        | Ingenieros Prácticos y Tecnólogos Operativos _(Realista)_                | Aprobado |

### Interpretación de Casos Borde (Perfiles sin inclinación marcada)

- **Comportamiento esperado del algoritmo:** K-Means particiona todo el espacio vectorial en $K=6$ regiones contiguas mediante distancia euclidiana. Ante entradas uniformes (casos 7 y 8), el modelo mantiene estabilidad numérica y asigna el centroide más cercano en el espacio estandarizado sin arrojar valores nulos o excepciones.
- **Regla sugerida para integración (Módulo C3 / UI):** Si un usuario responde el cuestionario de entrada con varianza nula o mínima ($\sigma < 0.3$ entre sus 6 puntajes), la capa de aplicación puede activar un flujo de _"Perfil Exploratorio"_ antes de consultar el arquetipo asignado por el modelo.

\_
