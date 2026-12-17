"""Atlas AI #19. Regresión salarial condicionada a conseguir empleo."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA = Path(__file__).resolve().parents[2] / "data/processed/salary_skills_clean.csv"
TARGET = "salary_lpa"
EXCLUDED = {
    "student_id", "placed", "company_type", "job_role",
    "skill_score", "resume_score", TARGET,
}
BINARY = ["python_skill", "dsa_skill", "ml_skill", "web_dev_skill"]
COUNTS = ["internships", "projects", "backlogs"]
INTEGER = BINARY + COUNTS
NUMERIC = ["cgpa", "coding_score", "communication_score", "aptitude_score", *INTEGER]
CATEGORICAL = ["branch", "college_tier"]
FEATURES = NUMERIC + CATEGORICAL


def validate(frame: pd.DataFrame, *, training: bool = False) -> None:
    """Comprueba el CSV completo o un lote de perfiles sin objetivo."""
    if training and len(frame) != 7702:
        raise ValueError("Se esperaban 7702 registros")
    expected = set(FEATURES)
    if training:
        expected.add(TARGET)
    forbidden = EXCLUDED.intersection(frame.columns)
    if training:
        forbidden.discard(TARGET)
    if forbidden:
        raise ValueError(f"Variables excluidas: {sorted(forbidden)}")
    if not frame.columns.is_unique:
        raise ValueError("Hay nombres de columnas duplicados")
    if set(frame.columns) != expected:
        raise ValueError(f"Esquema incorrecto: {expected.symmetric_difference(frame.columns)}")
    missing = frame.isna().any()
    if missing.any():
        raise ValueError(f"Valores nulos o NaN en: {', '.join(missing[missing].index)}")
    if not frame["branch"].map(lambda value: isinstance(value, str) and bool(value.strip())).all():
        raise ValueError("branch debe contener texto no vacío")
    for col in sorted(expected - {"branch"}):
        if frame[col].dtype.kind not in "iuf" or not np.isfinite(frame[col]).all():
            raise ValueError(f"{col} debe contener números finitos")
    for col in BINARY:
        if not pd.api.types.is_integer_dtype(frame[col]) or not frame[col].isin([0, 1]).all():
            raise ValueError(f"{col} solo admite los enteros 0 o 1")
    for col in COUNTS:
        if not pd.api.types.is_integer_dtype(frame[col]) or (frame[col] < 0).any():
            raise ValueError(f"{col} debe ser un entero no negativo")
    if not pd.api.types.is_integer_dtype(frame["college_tier"]):
        raise ValueError("college_tier debe ser entero")
    if not frame["cgpa"].between(0, 10).all():
        raise ValueError("cgpa debe estar entre 0 y 10, ambos incluidos")


def train(frame: pd.DataFrame):
    """Devuelve los modelos ajustados y la muestra común de prueba."""
    validate(frame, training=True)
    x_train, x_test, y_train, y_test = train_test_split(
        frame[FEATURES], frame[TARGET], test_size=0.2, random_state=42
    )
    preprocess = ColumnTransformer([
        ("numeric", StandardScaler(), NUMERIC),
        ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ])
    ridge = Pipeline([("preprocess", preprocess), ("ridge", Ridge(alpha=1.0))])
    models = {"Dummy": DummyRegressor(strategy="median"), "Ridge": ridge}
    for model in models.values():
        model.fit(x_train, y_train)
    return models, x_test, y_test


def evaluate(model, x_test: pd.DataFrame, y_test: pd.Series) -> dict:
    """Calcula errores en LPA y el coeficiente de determinación."""
    predictions = model.predict(x_test)
    return {
        "RMSE": np.sqrt(mean_squared_error(y_test, predictions)),
        "MAE": mean_absolute_error(y_test, predictions),
        "R²": r2_score(y_test, predictions),
    }


def predict_salary(model, profile: dict) -> float:
    """Estima el salario anual de un perfil en LPA."""
    frame = pd.DataFrame([profile])
    validate(frame)
    return float(model.predict(frame[FEATURES])[0])


EXAMPLE = {
    "cgpa": 8.0, "branch": "CSE", "college_tier": 2,
    "python_skill": 1, "dsa_skill": 1, "ml_skill": 0, "web_dev_skill": 1,
    "coding_score": 75.0, "communication_score": 8.0, "aptitude_score": 80.0,
    "internships": 1, "projects": 3, "backlogs": 0,
}


def main() -> None:
    frame = pd.read_csv(DATA)
    models, x_test, y_test = train(frame)
    print(f"Entrenamiento: {len(frame) - len(y_test)} | Prueba: {len(y_test)}")
    for name, model in models.items():
        metrics = evaluate(model, x_test, y_test)
        print(name, *(f"{key}={value:.6f}" for key, value in metrics.items()))
    print(f"Ejemplo Ridge: {predict_salary(models['Ridge'], EXAMPLE):.4f} LPA")


if __name__ == "__main__":
    main()
