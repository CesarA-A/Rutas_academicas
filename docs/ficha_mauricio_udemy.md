# Ficha Técnica — Módulo de Mauricio (Etapa 2: Regresión y Rutas Udemy)

## 1. Dataset Utilizado
- **Fuente:** Kaggle — `andrewmvd/udemy-courses` (`data/raw/udemy_courses.csv`)
- **Dimensiones originales:** 3,678 cursos × 12 columnas (`course_id`, `course_title`, `url`, `is_paid`, `price`, `num_subscribers`, `num_reviews`, `num_lectures`, `level`, `content_duration`, `published_timestamp`, `subject`).
- **Archivo limpio:** `data/processed/udemy_clean.csv` (**3,671 filas × 15 columnas**).

## 2. Problemas de Limpieza Resueltos
1. **Valores nulos:** 0 valores nulos en las 12 columnas originales.
2. **Duplicados:** Se detectaron y eliminaron **6 filas duplicadas** por `course_id`.
3. **Registros sin contenido real:** Se eliminó **1 curso** (`course_id = 627332`) con `content_duration = 0` y `num_lectures = 0`.
4. **Estandarización y variables derivadas:** Se convirtió `published_timestamp` a formato `datetime` UTC y se agregaron `published_year`, `is_paid_int` y `price_per_hour`.

## 3. Modelo y Métricas (En progreso — Semanas 2 a 4)
- **Modelo asignado:** `RandomForestRegressor` + Filtro de Rutas por presupuesto (`presupuesto_usd`) y nivel (`Beginner Level` → `Intermediate Level` → `All Levels`).
- **Métricas (Semana 2–4):** *Pendiente de entrenamiento en Semana 2 (`src/models/udemy_route_model.py`).*

## 4. Tres Conclusiones Concretas del EDA (Semana 1)
1. **Desbalance moderado por área y concentración en niveles iniciales:** *Web Development* (1,200 cursos) y *Business Finance* (1,195) concentran ~65% del catálogo frente a *Musical Instruments* (680) y *Graphic Design* (603). Además, *All Levels* y *Beginner Level* suman la gran mayoría de la oferta, mientras *Expert Level* es minoritario.
2. **Asimetría positiva en precios y duraciones:** El precio promedio es de **\$66.12 USD** (mediana **\$45.00 USD**, DE **\$61.04 USD**, rango \$0–\$200 USD), y la duración promedio es de **4.10 horas** (mediana **2.00 h**, DE **6.06 h**). Existen cursos gratuitos (~8.4% del catálogo) que permiten armar rutas aun con presupuestos muy bajos.
3. **Diferencias claras entre áreas y fuerte relación duración–lecciones:** *Web Development* presenta los cursos más extensos y costosos en promedio (**5.60 h** y **\$77.04 USD**), mientras *Musical Instruments* es el área más corta y económica (**2.85 h** y **\$49.56 USD**). `content_duration` y `num_lectures` muestran una correlación positiva alta, lo cual respalda su uso como variables clave para modelar duración y carga de estudio en el `RandomForestRegressor`.
