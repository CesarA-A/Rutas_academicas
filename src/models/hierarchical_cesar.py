import os
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.preprocessing import StandardScaler

FEATURES = [
    "Realistic",
    "Investigative",
    "Artistic",
    "Social",
    "Enterprising",
    "Conventional",
]

NOMBRES_ARQUETIPOS = {
    0: "Creadores y Diseñadores Digitales (Artístico)",
    1: "Supervisores Operativos y de Gestión Administrativa (Convencional)",
    2: "Líderes Corporativos, Negocios y Gestión (Emprendedor-Convencional)",
    3: "Científicos Aplicados y Especialistas Técnicos (Investigador-Realista)",
    4: "Ingenieros Prácticos y Tecnólogos Operativos (Realista)",
    5: "Educadores, Salud y Bienestar Humano (Social-Investigador)",
}


def calcular_inercia_manual(X, labels):
    inercia = 0.0
    for cid in np.unique(labels):
        puntos = X[labels == cid]
        centroide = puntos.mean(axis=0)
        inercia += np.sum((puntos - centroide) ** 2)
    return float(inercia)


def comparar_modelos(X_scaled, k=6, random_state=42):
    # 1. K-Means
    km = KMeans(n_clusters=k, n_init="auto", random_state=random_state)
    labels_km = km.fit_predict(X_scaled)

    # 2. Jerárquico (Ward)
    hc = AgglomerativeClustering(n_clusters=k, linkage="ward")
    labels_hc = hc.fit_predict(X_scaled)

    comparativa = [
        {
            "Modelo": f"K-Means (K={k})",
            "Inercia (WCSS)": round(km.inertia_, 2),
            "Silhouette": round(silhouette_score(X_scaled, labels_km), 4),
            "Davies-Bouldin": round(davies_bouldin_score(X_scaled, labels_km), 4),
        },
        {
            "Modelo": f"Jerárquico Ward (K={k})",
            "Inercia (WCSS)": round(calcular_inercia_manual(X_scaled, labels_hc), 2),
            "Silhouette": round(silhouette_score(X_scaled, labels_hc), 4),
            "Davies-Bouldin": round(davies_bouldin_score(X_scaled, labels_hc), 4),
        },
    ]
    return pd.DataFrame(comparativa), km, labels_km, labels_hc


def graficar_pca_clusters(
    X_scaled,
    labels,
    model_kmeans,
    save_path="docs/img/onet_pca_clusters.png",
    random_state=42,
):
    pca = PCA(n_components=2, random_state=random_state)
    X_pca = pca.fit_transform(X_scaled)
    centroides_pca = pca.transform(model_kmeans.cluster_centers_)
    var_exp = pca.explained_variance_ratio_ * 100

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.figure(figsize=(10, 6.5))
    colores = plt.cm.tab10(np.linspace(0, 1, len(NOMBRES_ARQUETIPOS)))

    for cid, nombre in NOMBRES_ARQUETIPOS.items():
        mask = labels == cid
        etiqueta_corta = f"C{cid}: {nombre.split(' (')[0]}"
        plt.scatter(
            X_pca[mask, 0],
            X_pca[mask, 1],
            s=32,
            alpha=0.72,
            color=colores[cid],
            label=etiqueta_corta,
        )

    # Dibujar centroides
    plt.scatter(
        centroides_pca[:, 0],
        centroides_pca[:, 1],
        s=220,
        c="black",
        marker="X",
        edgecolors="white",
        linewidths=1.5,
        label="Centroides K-Means",
        zorder=5,
    )

    for cid, (cx, cy) in enumerate(centroides_pca):
        plt.annotate(
            f"C{cid}",
            (cx, cy),
            textcoords="offset points",
            xytext=(0, 9),
            ha="center",
            fontweight="bold",
            fontsize=9,
        )

    plt.title("Proyección PCA 2D de Arquetipos O*NET (K-Means K=6)")
    plt.xlabel(f"PC1 ({var_exp[0]:.1f}% varianza explicada)")
    plt.ylabel(f"PC2 ({var_exp[1]:.1f}% varianza explicada)")
    plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left", frameon=True, fontsize=8.5)
    plt.grid(True, linestyle="--", alpha=0.45)
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()


def entrenar(
    data_path="data/processed/onet_clean.csv",
    k_elegido=6,
    usar_escalado=True,
    model_output_path="models_saved/cesar_clustering_model.joblib",
    random_state=42,
):

  if not os.path.exists(data_path) and os.path.exists(
      "data/processed/career_advisor_clean.csv"
  ):
    data_path = "data/processed/career_advisor_clean.csv"

  df = pd.read_csv(data_path)
  X = df[FEATURES]

  scaler = StandardScaler() if usar_escalado else None
  X_procesado = scaler.fit_transform(X) if usar_escalado else X.values

  # 1. Comparar K-Means vs Jerárquico (Ward)
  df_comparativa, model_final, labels_km, _ = comparar_modelos(
      X_procesado, k=k_elegido, random_state=random_state
  )
  print("\n--- Comparativa K-Means vs Jerárquico (Ward) ---")
  print(df_comparativa.to_string(index=False))

  # 2. Asignar clúster ganador (K-Means) y generar PCA 2D
  df["cluster"] = labels_km
  df["arquetipo"] = df["cluster"].map(NOMBRES_ARQUETIPOS)
  graficar_pca_clusters(
      X_procesado,
      labels_km,
      model_final,
      save_path="docs/img/onet_pca_clusters.png",
      random_state=random_state,
  )

  # 3. Mostrar ejemplos reales de ocupaciones por arquetipo
  cols_texto = [c for c in df.columns if "title" in c.lower() or "occ" in c.lower()]
  if cols_texto:
    col_titulo = cols_texto[0]
    print("\n--- Ejemplos de Ocupaciones Reales O*NET por Arquetipo ---")
    for cid in range(k_elegido):
      ejemplos = df[df["cluster"] == cid][col_titulo].head(3).tolist()
      print(f"C{cid} ({NOMBRES_ARQUETIPOS[cid]}): {', '.join(map(str, ejemplos))}")

  # 4. Guardar artefacto final
  os.makedirs(os.path.dirname(model_output_path), exist_ok=True)
  artefacto = {
      "model": model_final,
      "model_type": "KMeans",
      "scaler": scaler,
      "features": FEATURES,
      "k": k_elegido,
      "archetype_names": NOMBRES_ARQUETIPOS,
      "scaled": usar_escalado,
  }
  joblib.dump(artefacto, model_output_path)
  print(f"\nModelo final guardado en: {model_output_path}")

  return artefacto, df_comparativa


def predecir(
    perfil_riasec, model_path="models_saved/cesar_clustering_model.joblib"
):
  artefacto = joblib.load(model_path)
  model = artefacto["model"]
  scaler = artefacto["scaler"]
  features = artefacto["features"]
  nombres = artefacto["archetype_names"]

  if isinstance(perfil_riasec, dict):
    df_input = pd.DataFrame(
        [[perfil_riasec[f] for f in features]], columns=features
    )
  else:
    df_input = pd.DataFrame([perfil_riasec], columns=features)

  X_in = scaler.transform(df_input) if scaler is not None else df_input.values
  cluster_id = int(model.predict(X_in)[0])
  arquetipo = nombres.get(cluster_id, f"Clúster {cluster_id}")

  return {"cluster": cluster_id, "arquetipo": arquetipo}


if __name__ == "__main__":
  entrenar(usar_escalado=True, k_elegido=6)

  perfil_ejemplo = {
      "Realistic": 2.5,
      "Investigative": 6.5,
      "Artistic": 3.0,
      "Social": 2.0,
      "Enterprising": 2.5,
      "Conventional": 5.0,
  }
  print(f"\nPredicción perfil ejemplo: {predecir(perfil_ejemplo)}")
