import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, davies_bouldin_score

FEATURES = [
    "Realistic",
    "Investigative",
    "Artistic",
    "Social",
    "Enterprising",
    "Conventional",
]

NOMBRES_ARQUETIPOS = {
    0: "Creadores y Diseñadores Digitales (Artístico)",                      # Artistic: 5.74
    1: "Supervisores Operativos y de Gestión Administrativa (Convencional)",  # Conventional: 6.32
    2: "Líderes Corporativos, Negocios y Gestión (Emprendedor-Convencional)",# Enterprising: 5.63, Conventional: 4.92
    3: "Científicos Aplicados y Especialistas Técnicos (Investigador-Realista)", # Investigative: 5.51, Realistic: 4.97
    4: "Ingenieros Prácticos y Tecnólogos Operativos (Realista)",            # Realistic: 6.61
    5: "Educadores, Salud y Bienestar Humano (Social-Investigador)",         # Social: 6.02, Investigative: 4.65
}

def evaluar_k(X_scaled, k_values=range(3, 9), random_state=42, save_plot_path="docs/img/onet_codo_kmeans.png"):
    """Evalúa K en {3..8}, guarda la gráfica del codo y retorna tabla de métricas."""
    resultados = []
    inertias = []

    for k in k_values:
        km = KMeans(n_clusters=k, n_init="auto", random_state=random_state)
        labels = km.fit_predict(X_scaled)
        inercia = km.inertia_
        sil = silhouette_score(X_scaled, labels)
        db = davies_bouldin_score(X_scaled, labels)

        inertias.append(inercia)
        resultados.append({
            "K": k,
            "Inercia (WCSS)": round(inercia, 2),
            "Silhouette": round(sil, 4),
            "Davies-Bouldin": round(db, 4),
        })

    # Guardar gráfica del codo
    os.makedirs(os.path.dirname(save_plot_path), exist_ok=True)
    plt.figure(figsize=(8, 4.5))
    plt.plot(list(k_values), inertias, marker="o", linestyle="-", color="#1f77b4")
    plt.title("Método del Codo para K-Means (O*NET Escala Normalizada)")
    plt.xlabel("Número de clústeres (K)")
    plt.ylabel("Inercia (WCSS)")
    plt.xticks(list(k_values))
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.savefig(save_plot_path, dpi=300, bbox_inches="tight")
    plt.close()

    return pd.DataFrame(resultados)


def entrenar(
    data_path="data/processed/onet_clean.csv",
    k_elegido=6,
    usar_escalado=True,
    model_output_path="models_saved/kmeans_archetypes.joblib",
    random_state=42,
):
    if not os.path.exists(data_path) and os.path.exists("data/processed/career_advisor_clean.csv"):
        data_path = "data/processed/career_advisor_clean.csv"

    df = pd.read_csv(data_path)
    X = df[FEATURES]

    scaler = StandardScaler() if usar_escalado else None
    X_procesado = scaler.fit_transform(X) if usar_escalado else X.values

    df_metricas = evaluar_k(X_procesado, k_values=range(3, 9), random_state=random_state)
    print("\t Tabla de Métricas (K = 3..8) ")
    print(df_metricas.to_string(index=False))

    #Entrenamiento final
    model_final = KMeans(n_clusters=k_elegido, n_init="auto", random_state=random_state)
    df["cluster"] = model_final.fit_predict(X_procesado)
    df["arquetipo"] = df["cluster"].map(NOMBRES_ARQUETIPOS)

    os.makedirs(os.path.dirname(model_output_path), exist_ok=True)
    artefacto = {
        "model": model_final,
        "scaler": scaler,
        "features": FEATURES,
        "k": k_elegido,
        "archetype_names": NOMBRES_ARQUETIPOS,
        "scaled": usar_escalado,
    }
    resumen = df.groupby("cluster")[FEATURES].mean().round(2)
    resumen["total"] = df["cluster"].value_counts()
    print("\n--- Promedios por Clúster (Escalado) ---")
    print(resumen.to_string())



    joblib.dump(artefacto, model_output_path)
    print(f"\n Modelo guardado en: {model_output_path}")

    return artefacto, df_metricas


def predecir(perfil_riasec, model_path="models_saved/kmeans_archetypes.joblib"):
    """
    Predice el clúster y arquetipo para un perfil de ejemplo.
    perfil_riasec: dict o lista con los 6 valores RIASEC.
    """
    artefacto = joblib.load(model_path)
    model = artefacto["model"]
    scaler = artefacto["scaler"]
    features = artefacto["features"]
    nombres = artefacto["archetype_names"]

    if isinstance(perfil_riasec, dict):
        df_input = pd.DataFrame([[perfil_riasec[f] for f in features]], columns=features)
    else:
        df_input = pd.DataFrame([perfil_riasec], columns=features)

    X_in = scaler.transform(df_input) if scaler is not None else df_input.values
    cluster_id = int(model.predict(X_in)[0])
    arquetipo = nombres.get(cluster_id, f"Clúster {cluster_id}")

    return {"cluster": cluster_id, "arquetipo": arquetipo}


if __name__ == "__main__":

    _ , df_metricas = entrenar(usar_escalado=True, k_elegido=6)
    perfil_ejemplo = { 
        "Realistic": 2.5,
        "Investigative": 6.5,
        "Artistic": 3.0,
        "Social": 2.0,
        "Enterprising": 2.5,
        "Conventional": 5.0,
    }

# Imprime en formato Markdown para copiar y pegar directo en docs/ficha_cesar_clustering.md
    print("\n--- Copia esto en docs/ficha_cesar_clustering.md ---")
    print(df_metricas)

    resultado = predecir(perfil_ejemplo)
    print(f"\n Predicción perfil ejemplo: {resultado}")
