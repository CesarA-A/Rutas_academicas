"""Módulo de rutas de estudio Udemy y Random Forest Regressor v1 (Issue #23).

Predice la duración del curso (`content_duration`) sin fuga de datos
(excluyendo explícitamente `num_lectures` y `price_per_hour`) y genera rutas
de aprendizaje ordenadas por score de calidad dentro de restricciones de
categoría, presupuesto, plazo, idioma y nivel.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

RANDOM_STATE = 42
TARGET_COL = "content_duration"
NUMERIC_FEATURES = [
    "price",
    "is_paid_int",
    "avg_rating",
    "num_reviews",
    "num_subscribers",
    "published_year",
]
CATEGORICAL_FEATURES = ["category", "language", "subcategory"]
FEATURE_COLS = NUMERIC_FEATURES + CATEGORICAL_FEATURES
LEAKAGE_EXCLUDED_COLS = {"num_lectures", "price_per_hour"}

# Mapeo provisional carrera -> categoría Udemy (13 categorías de udemy_clean.csv)
# Nota: se congelará definitivamente junto con el contrato de interfaces (Issue #2 / A1).
CARRERA_A_CATEGORIA_UDEMY: dict[str, str] = {
    "data scientist": "Development",
    "data analyst": "Development",
    "machine learning engineer": "Development",
    "software engineer": "Development",
    "web developer": "Development",
    "cloud engineer": "IT & Software",
    "cybersecurity analyst": "IT & Software",
    "network engineer": "IT & Software",
    "devops engineer": "IT & Software",
    "business analyst": "Business",
    "project manager": "Business",
    "financial analyst": "Finance & Accounting",
    "digital marketer": "Marketing",
    "ux designer": "Design",
    "graphic designer": "Design",
    "teacher": "Teaching & Academics",
}


def cargar_dataset_udemy(
    csv_path: str | Path = "data/processed/udemy_clean.csv",
) -> pd.DataFrame:
    """Carga el dataset limpio de Udemy y valida que no falten columnas clave."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"No se encontró el dataset limpio en: {path}")

    df = pd.read_csv(path)
    required = set(FEATURE_COLS + [TARGET_COL, "title", "course_url"])
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Faltan columnas requeridas en el dataset: {sorted(missing)}")
    return df


def _build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", "passthrough", NUMERIC_FEATURES),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", min_frequency=50),
                CATEGORICAL_FEATURES,
            ),
        ]
    )


def entrenar_y_evaluar_modelos(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = RANDOM_STATE,
) -> dict[str, Any]:
    """Entrena Baseline (mediana) vs Random Forest Regressor v1 sin fuga de datos."""
    assert LEAKAGE_EXCLUDED_COLS.isdisjoint(FEATURE_COLS), (
        "Error de fuga de datos: num_lectures o price_per_hour están en FEATURE_COLS"
    )

    X = df[FEATURE_COLS].copy()
    y = df[TARGET_COL].astype(float).copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    baseline = DummyRegressor(strategy="median")
    baseline.fit(X_train, y_train)
    y_pred_base = baseline.predict(X_test)

    rf_pipeline = Pipeline(
        steps=[
            ("preprocessor", _build_preprocessor()),
            (
                "regressor",
                RandomForestRegressor(
                    n_estimators=100,
                    max_depth=15,
                    min_samples_leaf=5,
                    random_state=random_state,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    rf_pipeline.fit(X_train, y_train)
    y_pred_rf = rf_pipeline.predict(X_test)

    metricas_baseline = {
        "rmse": float(root_mean_squared_error(y_test, y_pred_base)),
        "mae": float(mean_absolute_error(y_test, y_pred_base)),
        "r2": float(r2_score(y_test, y_pred_base)),
    }
    metricas_rf = {
        "rmse": float(root_mean_squared_error(y_test, y_pred_rf)),
        "mae": float(mean_absolute_error(y_test, y_pred_rf)),
        "r2": float(r2_score(y_test, y_pred_rf)),
    }

    return {
        "baseline_median": metricas_baseline,
        "random_forest_v1": metricas_rf,
        "modelo": rf_pipeline,
        "n_train": len(X_train),
        "n_test": len(X_test),
        "features": list(FEATURE_COLS),
        "excluded_leakage": sorted(LEAKAGE_EXCLUDED_COLS),
    }


def calcular_score_calidad(df: pd.DataFrame) -> pd.Series:
    """Score compuesto de calidad combinando rating bayesiano, reseñas y suscriptores."""
    C = df["avg_rating"].mean()
    m = 50.0
    v = df["num_reviews"].clip(lower=0)
    R = df["avg_rating"].clip(lower=0, upper=5)
    bayesian_rating = (v / (v + m)) * R + (m / (v + m)) * C

    pop_reviews = np.log1p(v)
    pop_subs = np.log1p(df["num_subscribers"].clip(lower=0))

    norm_rating = bayesian_rating / 5.0
    norm_reviews = pop_reviews / max(pop_reviews.max(), 1e-9)
    norm_subs = pop_subs / max(pop_subs.max(), 1e-9)

    return 0.55 * norm_rating + 0.25 * norm_reviews + 0.20 * norm_subs


def _resolver_categoria(df: pd.DataFrame, carrera_o_categoria: str) -> tuple[str | None, str]:
    """Resuelve una carrera o categoría directa a una de las 13 categorías de Udemy."""
    categorias_validas = {c.lower(): c for c in df["category"].dropna().unique()}
    clave = carrera_o_categoria.strip().lower()

    if clave in categorias_validas:
        return categorias_validas[clave], "categoria_directa"
    if clave in CARRERA_A_CATEGORIA_UDEMY:
        return CARRERA_A_CATEGORIA_UDEMY[clave], "mapeo_carrera"
    return None, "sin_mapeo"


def recomendar_ruta_udemy(
    df: pd.DataFrame,
    carrera_o_categoria: str,
    presupuesto_max_usd: float,
    plazo_horas: float,
    idioma: str | None = None,
    nivel: str | None = None,
    max_cursos: int = 5,
    modelo: Pipeline | None = None,
) -> dict[str, Any]:
    """Filtra cursos por restricciones, los ordena por calidad y arma una ruta."""
    categoria, origen_mapeo = _resolver_categoria(df, carrera_o_categoria)
    if categoria is None:
        return {
            "status": "sin_coincidencias",
            "categoria_udemy": None,
            "origen_mapeo": origen_mapeo,
            "mensaje": (
                f"No se encontró mapeo de '{carrera_o_categoria}' a una categoría Udemy."
            ),
            "alternativa": "Usa una categoría válida (ej. 'Development', 'Business', 'IT & Software').",
            "cursos": [],
            "costo_total_usd": 0.0,
            "duracion_total_horas": 0.0,
        }

    candidatos = df[df["category"] == categoria].copy()

    if idioma and idioma.strip().lower() not in {"ambos", "all", "cualquiera"}:
        candidatos = candidatos[
            candidatos["language"].str.lower() == idioma.strip().lower()
        ]

    # El dataset limpio no tiene columna explícita de nivel; si se pide nivel,
    # se aplica un filtro ligero por título/tópico con respaldo automático si queda vacío.
    if nivel and nivel.strip():
        nivel_kw = nivel.strip().lower()
        mask_nivel = (
            candidatos["title"].str.lower().str.contains(nivel_kw, regex=False, na=False)
            | candidatos["topic"].str.lower().str.contains(nivel_kw, regex=False, na=False)
        )
        if mask_nivel.any():
            candidatos = candidatos[mask_nivel]

    candidatos = candidatos[
        (candidatos["price"] <= presupuesto_max_usd)
        & (candidatos["content_duration"] <= plazo_horas)
    ].copy()

    if candidatos.empty:
        return {
            "status": "sin_coincidencias",
            "categoria_udemy": categoria,
            "origen_mapeo": origen_mapeo,
            "mensaje": (
                f"No hay cursos en '{categoria}' con presupuesto <= ${presupuesto_max_usd:.2f} USD "
                f"y duración <= {plazo_horas:.1f} h."
            ),
            "alternativa": (
                "Intenta ampliar el plazo en horas, permitir idioma 'Ambos' o buscar cursos gratuitos ($0)."
            ),
            "cursos": [],
            "costo_total_usd": 0.0,
            "duracion_total_horas": 0.0,
        }

    candidatos["quality_score"] = calcular_score_calidad(candidatos)
    candidatos = candidatos.sort_values(
        by=["quality_score", "avg_rating", "num_reviews"],
        ascending=[False, False, False],
    )

    ruta: list[dict[str, Any]] = []
    costo_acum = 0.0
    horas_acum = 0.0

    for _, row in candidatos.iterrows():
        precio = float(row["price"])
        duracion = float(row["content_duration"])
        if costo_acum + precio <= presupuesto_max_usd and horas_acum + duracion <= plazo_horas:
            item: dict[str, Any] = {
                "title": row["title"],
                "category": row["category"],
                "subcategory": row["subcategory"],
                "language": row["language"],
                "price_usd": round(precio, 2),
                "content_duration_h": round(duracion, 2),
                "avg_rating": round(float(row["avg_rating"]), 2),
                "num_reviews": int(row["num_reviews"]),
                "quality_score": round(float(row["quality_score"]), 4),
                "course_url": row["course_url"],
            }
            if modelo is not None:
                pred_h = float(modelo.predict(pd.DataFrame([row[FEATURE_COLS]]))[0])
                item["duracion_estimada_rf_h"] = round(pred_h, 2)
            ruta.append(item)
            costo_acum += precio
            horas_acum += duracion
            if len(ruta) >= max_cursos:
                break

    if not ruta:
        return {
            "status": "sin_coincidencias",
            "categoria_udemy": categoria,
            "origen_mapeo": origen_mapeo,
            "mensaje": "Ninguna combinación de cursos cupo dentro del presupuesto y plazo acumulado.",
            "alternativa": "Aumenta ligeramente el presupuesto o el plazo disponible.",
            "cursos": [],
            "costo_total_usd": 0.0,
            "duracion_total_horas": 0.0,
        }

    return {
        "status": "ok",
        "categoria_udemy": categoria,
        "origen_mapeo": origen_mapeo,
        "total_cursos": len(ruta),
        "costo_total_usd": round(costo_acum, 2),
        "duracion_total_horas": round(horas_acum, 2),
        "cursos": ruta,
    }


if __name__ == "__main__":
    df_udemy = cargar_dataset_udemy()
    resultados = entrenar_y_evaluar_modelos(df_udemy)

    base = resultados["baseline_median"]
    rf = resultados["random_forest_v1"]

    print("=== Evaluación Random Forest Regressor v1 (Target: content_duration) ===")
    print(f"Train: {resultados['n_train']} | Test: {resultados['n_test']} | Seed: {RANDOM_STATE}")
    print(f"Features ({len(resultados['features'])}): {resultados['features']}")
    print(f"Excluidas por fuga: {resultados['excluded_leakage']}")
    print("-" * 72)
    print(f"{'Modelo':<28} {'RMSE':>10} {'MAE':>10} {'R2':>10}")
    print(f"{'Baseline (Mediana)':<28} {base['rmse']:>10.4f} {base['mae']:>10.4f} {base['r2']:>10.4f}")
    print(f"{'Random Forest Regressor v1':<28} {rf['rmse']:>10.4f} {rf['mae']:>10.4f} {rf['r2']:>10.4f}")
    print("-" * 72)

    perfiles_prueba = [
        ("Data Scientist", 50.0, 20.0, "English", None),
        ("Web Developer", 0.0, 10.0, "Spanish", None),
        ("Data Scientist", 0.0, 0.2, "Spanish", None),
    ]

    for carrera, presupuesto, plazo, idioma, nivel in perfiles_prueba:
        print(
            f"\n>>> Perfil: {carrera} | Presupuesto: ${presupuesto:.2f} | "
            f"Plazo: {plazo}h | Idioma: {idioma}"
        )
        res = recomendar_ruta_udemy(
            df=df_udemy,
            carrera_o_categoria=carrera,
            presupuesto_max_usd=presupuesto,
            plazo_horas=plazo,
            idioma=idioma,
            nivel=nivel,
            max_cursos=3,
            modelo=resultados["modelo"],
        )
        print(f"Status: {res['status']} | Categoría: {res['categoria_udemy']}")
        if res["status"] == "ok":
            print(
                f"Cursos: {res['total_cursos']} | Costo total: ${res['costo_total_usd']:.2f} | "
                f"Duración total: {res['duracion_total_horas']:.2f}h"
            )
            for idx, c in enumerate(res["cursos"], start=1):
                print(
                    f"  {idx}. {c['title']} (${c['price_usd']}, {c['content_duration_h']}h, "
                    f"est_RF={c.get('duracion_estimada_rf_h')}h, rating={c['avg_rating']}, "
                    f"score={c['quality_score']})"
                )
        else:
            print(f"Mensaje: {res['mensaje']}")
            print(f"Alternativa: {res['alternativa']}")
