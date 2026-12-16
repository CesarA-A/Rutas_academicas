# Atlas AI — Ruta Académica

Sistema de orientación vocacional y rutas de aprendizaje personalizadas basado en Ciencia de Datos y Machine Learning, desarrollado para **Samsung Innovation Campus** y alineado con los Objetivos de Desarrollo Sostenible **ODS 4 (Educación de calidad)** y **ODS 8 (Trabajo decente y crecimiento económico)**.

---

## Equipo y Módulos

| Integrante | GitHub | Etapa | Módulo | Archivos principales |
|---|---|---|---|---|
| **César** | [@CesarA-A](https://github.com/CesarA-A) | Etapa 1 | Agrupamiento O*NET (arquetipos de interés) | `notebooks/01_eda_cesar_onet.ipynb`, `src/models/kmeans_archetypes.py` |
| **Nicole** | [@NMartAlb](https://github.com/NMartAlb) | Etapa 1 | Clasificación Career Advisor | `notebooks/02_eda_nicole_career.ipynb`, `src/models/career_classifier.py` |
| **David** | [@DavidHerndz](https://github.com/DavidHerndz) | Etapa 2 | Regresión Salarial e Interfaz Streamlit | `notebooks/03_eda_david_salary.ipynb`, `src/models/salary_regressor.py`, `app/main_app.py` |
| **Mauricio** | [@Maurisantiagol](https://github.com/Maurisantiagol) | Etapa 2 | Rutas de Estudio Udemy | `notebooks/04_eda_mauricio_udemy.ipynb`, `src/models/udemy_route_model.py`, `docs/ficha_mauricio_udemy.md` |

---

## Estructura del Repositorio

```text
Rutas_academicas/
├── app/
│   └── main_app.py                  # Interfaz web en Streamlit (integración en progreso)
├── data/
│   ├── raw/                         # Datasets originales sin modificar
│   └── processed/                   # Datasets limpios listos para modelado
├── docs/
│   ├── img/                         # Gráficas de EDA y resultados
│   ├── ficha_mauricio_udemy.md      # Ficha técnica del módulo Udemy
│   └── index.md                     # Sitio de documentación (GitHub Pages)
├── models_saved/                    # Modelos serializados (.joblib)
├── notebooks/
│   ├── 01_eda_cesar_onet.ipynb
│   ├── 02_eda_nicole_career.ipynb
│   ├── 03_eda_david_salary.ipynb
│   └── 04_eda_mauricio_udemy.ipynb
├── presentation/
│   └── Atlas_AI_Final.pptx          # Presentación final del proyecto
├── src/
│   ├── models/
│   │   ├── kmeans_archetypes.py
│   │   ├── career_classifier.py
│   │   ├── salary_regressor.py
│   │   └── udemy_route_model.py
│   ├── baseline_rules.py
│   ├── optional_llm.py
│   └── pipeline.py                  # Orquestador del pipeline completo
├── CONTRIBUTING.md                  # Reglas de ramas, PRs y matriz de revisión
├── README.md
└── requirements.txt
```

---

## Instalación desde cero

1. **Clonar el repositorio:**

```bash
git clone https://github.com/CesarA-A/Rutas_academicas.git
cd Rutas_academicas
```

2. **Crear y activar un entorno virtual:**

- **Windows (PowerShell):**
  ```powershell
  python -m venv .venv
  .\.venv\Scripts\Activate.ps1
  ```
- **Linux / macOS:**
  ```bash
  python3 -m venv .venv
  source .venv/bin/activate
  ```

3. **Instalar dependencias:**

```bash
pip install -r requirements.txt
```

---

## Cómo ejecutar

- **Notebooks de EDA y modelado:**
  ```bash
  jupyter notebook notebooks/
  ```
- **Módulo de rutas Udemy (entrenamiento + pruebas de ejemplo):**
  ```bash
  python src/models/udemy_route_model.py
  ```
- **Pipeline integrado** *(en construcción, ver issue #2)*:
  ```bash
  python src/pipeline.py
  ```
- **Demo web en Streamlit** *(en construcción, ver issue #21)*:
  ```bash
  streamlit run app/main_app.py
  ```

---

## Cómo contribuir

Consulta [CONTRIBUTING.md](CONTRIBUTING.md) para conocer la convención de ramas, el flujo de Pull Requests, la matriz de revisión par y la definición de hecho.
