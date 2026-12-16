import os
from pathlib import Path
import sys
import joblib

# Direcciona a la raíz del proyecto (Atlas/)
ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
  sys.path.insert(0, str(ROOT_DIR))

from src.models.cesar_clustering_model import FEATURES, predecir

MODEL_PATH = str(ROOT_DIR / "models_saved/kmeans_archetypes.joblib")


def test_artefacto_guardado_y_estructura():
  """Verifica que el modelo ya entrenado exista y contenga las claves esperadas."""
  assert os.path.exists(
      MODEL_PATH
  ), f"No se encontró el modelo en {MODEL_PATH}"
  artefacto = joblib.load(MODEL_PATH)

  assert artefacto["k"] == 6
  assert artefacto["scaled"] is True
  assert artefacto["features"] == FEATURES
  assert artefacto["scaler"] is not None


def test_prediccion_arquetipos_puros():
  """Verifica que los 6 perfiles RIASEC dominantes caigan en su arquetipo esperado (0..5)."""
  casos_esperados = [
      (
          "1. Artístico puro",
          {
              "Realistic": 1.5,
              "Investigative": 2.0,
              "Artistic": 6.8,
              "Social": 2.5,
              "Enterprising": 2.0,
              "Conventional": 1.5,
          },
          0,
      ),
      (
          "2. Convencional puro",
          {
              "Realistic": 2.0,
              "Investigative": 2.0,
              "Artistic": 1.0,
              "Social": 2.0,
              "Enterprising": 3.0,
              "Conventional": 6.8,
          },
          1,
      ),
      (
          "3. Emprendedor",
          {
              "Realistic": 2.0,
              "Investigative": 2.0,
              "Artistic": 2.0,
              "Social": 4.0,
              "Enterprising": 6.5,
              "Conventional": 5.0,
          },
          2,
      ),
      (
          "4. Investigador",
          {
              "Realistic": 4.5,
              "Investigative": 6.8,
              "Artistic": 2.0,
              "Social": 2.0,
              "Enterprising": 1.5,
              "Conventional": 3.5,
          },
          3,
      ),
      (
          "5. Realista puro",
          {
              "Realistic": 6.8,
              "Investigative": 2.5,
              "Artistic": 1.0,
              "Social": 1.5,
              "Enterprising": 1.5,
              "Conventional": 3.5,
          },
          4,
      ),
      (
          "6. Social puro",
          {
              "Realistic": 2.0,
              "Investigative": 4.5,
              "Artistic": 2.5,
              "Social": 6.8,
              "Enterprising": 2.5,
              "Conventional": 2.5,
          },
          5,
      ),
  ]

  for nombre, perfil, cluster_esperado in casos_esperados:
    res = predecir(perfil, model_path=MODEL_PATH)
    assert isinstance(res["cluster"], int)
    assert isinstance(res["arquetipo"], str)
    assert (
        res["cluster"] == cluster_esperado
    ), f"Fallo en {nombre}: se esperaba {cluster_esperado}, obtuvo {res['cluster']}"


def test_prediccion_formato_lista_y_casos_borde():
  """Verifica que predecir() acepte listas y maneje perfiles planos sin errores."""
  perfil_lista = [2.5, 6.5, 3.0, 2.0, 2.5, 5.0]
  res_lista = predecir(perfil_lista, model_path=MODEL_PATH)
  assert res_lista["cluster"] == 3

  for valor in [3.5, 1.0]:
    perfil_plano = {f: valor for f in FEATURES}
    res_borde = predecir(perfil_plano, model_path=MODEL_PATH)
    assert 0 <= res_borde["cluster"] <= 5


if __name__ == "__main__":
  test_artefacto_guardado_y_estructura()
  test_prediccion_arquetipos_puros()
  test_prediccion_formato_lista_y_casos_borde()
  print("¡Todas las pruebas pasaron usando models_saved/kmeans_archetypes.joblib!")
