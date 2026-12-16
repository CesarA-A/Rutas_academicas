# Ficha Técnica — Módulo de Mauricio (Etapa 2: Regresión y Rutas Udemy)

## 1. Dataset Utilizado
- **Fuente:** Kaggle — `hossaingh/udemy-courses` (`data/raw/Course_info.csv`, 209,734 cursos × 20 columnas).
- **Archivo limpio:** `data/processed/udemy_clean.csv` (**99,235 filas × 17 columnas**, ~19.9 MB).
- **Cobertura:** **13 categorías** (*Development, IT & Software, Teaching & Academics, Business, Personal Development, Design, Lifestyle, Health & Fitness, Marketing, Finance & Accounting, Office Productivity, Music, Photography & Video*), **130 subcategorías** y cursos en **inglés (86,702)** y **español (12,533)**.

## 2. Problemas de Limpieza Resueltos
1. **Valores nulos y duplicados:** Se verificó deduplicación por `id` (0 duplicados) y se imputaron los nulos de `topic` usando `subcategory`.
2. **Registros sin contenido ni actividad:** Se conservaron únicamente cursos con `content_length_min > 0`, `num_lectures > 0` y `num_reviews >= 5` para evitar cursos vacíos o sin validación real.
3. **Filtrado de idioma y estandarización:** Se filtró a `English` y `Spanish`, se convirtió `content_length_min` a `content_duration` en horas, `published_time` a `published_year` y se calculó `price_per_hour`.

## 3. Modelo y Métricas (Semana 2 — v1)
- **Script:** `src/models/udemy_route_model.py` (`train_test_split` 80/20 con `random_state=42`: 79,388 train / 19,847 test).
- **Target:** `content_duration` (horas).
- **Variables predictoras (9):** `price`, `is_paid_int`, `avg_rating`, `num_reviews`, `num_subscribers`, `published_year`, `category`, `language`, `subcategory` (One-Hot Encoding ajustado únicamente sobre train).
- **Variables excluidas por fuga de datos:** `num_lectures` y `price_per_hour`.
- **Resultados vs. Baseline (Mediana):**

| Modelo | RMSE (h) | MAE (h) | R² |
|---|---:|---:|---:|
| Baseline (Mediana) | 8.4685 | 3.4377 | -0.0794 |
| **Random Forest Regressor v1** | **7.1829** | **3.1977** | **0.2234** |

- **Filtro de rutas y ranking:** `recomendar_ruta_udemy()` filtra por categoría (mapeo provisional carrera → categoría Udemy), presupuesto máximo (`price`), plazo acumulado (`content_duration`), idioma (`English`/`Spanish`) y nivel opcional, ordenando por un score compuesto de calidad (rating bayesiano + popularidad en reseñas y suscriptores) con respaldo controlado cuando no hay coincidencias.

## 4. Tres Conclusiones Concretas del EDA (Semana 1)
1. **Cobertura amplia compatible con Etapa 1:** Las 13 categorías y 130 subcategorías permiten enlazar perfiles tecnológicos (*Development*, *IT & Software*), administrativos (*Business*, *Finance & Accounting*, *Marketing*) y de docencia/salud/diseño con cursos reales en inglés y español.
2. **Asimetría positiva en precios y duraciones:** El precio promedio es de **\$74.30 USD** (mediana **\$39.99 USD**, DE **\$94.54 USD**) y la duración promedio es de **4.84 horas** (mediana **2.47 h**, DE **7.94 h**). El **12.59%** del catálogo limpio (12,490 cursos) es gratuito, permitiendo armar rutas incluso con presupuesto \$0.
3. **Calidad alta y variables predictoras consistentes:** La calificación promedio es de **4.29 / 5.0** (mediana **4.36**) tras filtrar cursos con al menos 5 reseñas, y `content_duration` mantiene una correlación fuerte con `num_lectures`, respaldando el entrenamiento del `RandomForestRegressor` en Semana 2.
