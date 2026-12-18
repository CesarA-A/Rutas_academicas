# Ficha Técnica Final: Modelo de Clustering de Arquetipos RIASEC (Atlas AI)

- **Responsable:** César (@CesarA-A) · **Módulo:** Agrupamiento (Semana S4)
- **Código fuente:** `src/models/hierarchical_cesar.py`
- **Artefacto serializado:** `models_saved/cesar_clustering_model.joblib`
- **Dataset y Features:** `data/processed/onet_clean.csv` ($N = 923$ ocupaciones) · 6 escalas RIASEC estandarizadas (`StandardScaler`, `random_state=42`)

---

## 1. Selección de $K$ y Comparativa de Algoritmos

Tras evaluar $K \in \{3..8\}$ mediante el método del codo y coeficiente de Silhouette (donde $K=6$ mostró el punto de inflexión principal con $\Delta\text{WCSS} = -350.09$), se comparó **K-Means** contra **Clustering Jerárquico Aglomerativo (Ward)** bajo el mismo escalado:

| Modelo                  | Inercia (WCSS) ↓ | Silhouette Score ↑ | Índice Davies-Bouldin ↓ |
| :---------------------- | :--------------: | :----------------: | :---------------------: |
| **K-Means ($K=6$)**     |   **1772.72**    |     **0.3353**     |       **1.1451**        |
| Jerárquico Ward ($K=6$) |     1998.08      |       0.2889       |         1.2502          |

### Justificación del Modelo Ganador: K-Means ($K=6$)

1. **Superioridad cuantitativa:** K-Means supera a Jerárquico (Ward) en las tres métricas evaluadas: reduce la inercia interna en un **11.3%**, mejora el índice Silhouette en **+0.0464 puntos** y logra menor solapamiento entre grupos (Davies-Bouldin `1.1451` vs. `1.2502`).
2. **Operatividad en producción (Módulo C4):** K-Means genera centroides explícitos que permiten clasificar nuevos perfiles de usuario en tiempo constante mediante `predecir()` sin requerir reentrenamiento ni almacenar la matriz completa de distancias.

---

## 2. Visualización PCA 2D y Arquetipos Resultantes

La proyección mediante Análisis de Componentes Principales (**PCA 2D**) confirma la diferenciación espacial de los 6 arquetipos y la ubicación de sus centroides:

![Proyección PCA 2D de Clústeres O*NET](img/onet_pca_clusters.png)

|   ID   | Arquetipo Asignado                                      | Escalas Dominantes                          | Ejemplos de Ocupaciones Reales (O\*NET)                                                                    |
| :----: | :------------------------------------------------------ | :------------------------------------------ | :--------------------------------------------------------------------------------------------------------- |
| **C0** | **Creadores y Diseñadores Digitales**                   | Artístico (`5.74`)                          | _Web and Digital Interface Designers, Video Game Designers, Architects_                                    |
| **C1** | **Supervisores Operativos y de Gestión Administrativa** | Convencional (`6.32`)                       | _Computer and Information Systems Managers, Treasurers and Controllers, Compliance Managers_               |
| **C2** | **Líderes Corporativos, Negocios y Gestión**            | Emprendedor (`5.63`), Convencional (`4.92`) | _Chief Executives, Chief Sustainability Officers, General and Operations Managers_                         |
| **C3** | **Científicos Aplicados y Especialistas Técnicos**      | Investigador (`5.51`), Realista (`4.97`)    | _Biofuels/Biodiesel Technology Managers, Water Resource Specialists, Brownfield Redevelopment Specialists_ |
| **C4** | **Ingenieros Prácticos y Tecnólogos Operativos**        | Realista (`6.61`)                           | _Electro-Mechanical and Mechatronics Technologists, Robotics Technicians, Photonics Technicians_           |
| **C5** | **Educadores, Salud y Bienestar Humano**                | Social (`6.02`), Investigador (`4.65`)      | _Training and Development Specialists, Park Naturalists, Epidemiologists_                                  |

---

## 3. Validación de Contrato e Integración (`predecir`)

- **Carga y predicción:** El artefacto `models_saved/cesar_clustering_model.joblib` empaqueta el modelo entrenado, el `StandardScaler` ajustado, el orden estricto de `FEATURES` y el diccionario de etiquetas.
- **Comportamiento en casos borde:** Validado con perfiles puros (6/6 aciertos) y perfiles uniformes de varianza nula ($\sigma = 0$), manteniendo estabilidad numérica sin valores nulos ni excepciones.
