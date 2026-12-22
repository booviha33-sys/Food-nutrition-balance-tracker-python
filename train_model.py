
import pandas as pd
import numpy as np
import os
import joblib
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA


# ==========================================
# 1. LOAD PREPARED DATASET
# ==========================================

data = pd.read_csv("processed/nutrition_complete.csv")

features = [
    "calories",
    "protein",
    "carbohydrates",
    "fat",
    "fiber",
    "iron"
]

X = data[features].copy()

print("Dataset loaded successfully!")
print("Dataset shape:", X.shape)


# ==========================================
# 2. DATA VALIDATION
# ==========================================

if X.isnull().any().any():
    raise ValueError("Missing values found in training data!")

if not np.isfinite(X.to_numpy()).all():
    raise ValueError("Invalid numerical values found!")

if (X < 0).any().any():
    raise ValueError("Negative nutritional values found!")

if len(X) < 9:
    raise ValueError("Not enough records for clustering!")

print("\nData validation successful!")


# ==========================================
# 3. FEATURE SCALING
# ==========================================

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

print("\nFeature scaling completed!")


# ==========================================
# 4. FIND OPTIMAL NUMBER OF CLUSTERS
# ==========================================

inertias = []
silhouette_scores = []

k_values = range(2, 9)

print("\nCLUSTER EVALUATION")
print("-" * 50)

for k in k_values:

    model = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    labels = model.fit_predict(X_scaled)

    inertia = model.inertia_
    score = silhouette_score(X_scaled, labels)

    inertias.append(inertia)
    silhouette_scores.append(score)

    print(
        f"K = {k} | "
        f"Inertia = {inertia:.2f} | "
        f"Silhouette Score = {score:.4f}"
    )


# ==========================================
# 5. SELECT BEST K USING SILHOUETTE SCORE
# ==========================================

best_index = np.argmax(silhouette_scores)

best_k = list(k_values)[best_index]

print("\nBest number of clusters:", best_k)

print(
    "Best silhouette score:",
    round(silhouette_scores[best_index], 4)
)


# ==========================================
# 6. TRAIN FINAL K-MEANS MODEL
# ==========================================

kmeans = KMeans(
    n_clusters=best_k,
    random_state=42,
    n_init=10
)

data["cluster"] = kmeans.fit_predict(X_scaled)

print("\nFinal K-Means model trained!")


# ==========================================
# 7. CLUSTER SUMMARY
# ==========================================

print("\nCLUSTER DISTRIBUTION")

print(data["cluster"].value_counts().sort_index())

cluster_summary = data.groupby("cluster")[features].mean()

print("\nAVERAGE NUTRITION BY CLUSTER")

print(cluster_summary.round(2))


# ==========================================
# 8. SAVE MODEL AND SCALER
# ==========================================

os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)

joblib.dump(
    {
        "model": kmeans,
        "scaler": scaler,
        "features": features
    },
    "models/food_cluster_model.pkl"
)

data.to_csv(
    "results/food_clusters.csv",
    index=False
)

cluster_summary.to_csv(
    "results/cluster_summary.csv"
)

print("\nModel and results saved successfully!")


# ==========================================
# 9. ELBOW METHOD GRAPH
# ==========================================

plt.figure(figsize=(8, 5))

plt.plot(
    list(k_values),
    inertias,
    marker="o"
)

plt.xlabel("Number of Clusters (K)")
plt.ylabel("Inertia")

plt.title("Elbow Method for K-Means")

plt.xticks(list(k_values))
plt.grid(True)

plt.savefig("results/elbow_method.png")
plt.show()


# ==========================================
# 10. SILHOUETTE SCORE GRAPH
# ==========================================

plt.figure(figsize=(8, 5))

plt.plot(
    list(k_values),
    silhouette_scores,
    marker="o"
)

plt.xlabel("Number of Clusters (K)")
plt.ylabel("Silhouette Score")

plt.title("Silhouette Score Analysis")

plt.xticks(list(k_values))
plt.grid(True)

plt.savefig("results/silhouette_analysis.png")
plt.show()


# ==========================================
# 11. PCA VISUALIZATION
# ==========================================

pca = PCA(n_components=2)

X_pca = pca.fit_transform(X_scaled)

plt.figure(figsize=(9, 6))

scatter = plt.scatter(
    X_pca[:, 0],
    X_pca[:, 1],
    c=data["cluster"],
    cmap="viridis",
    s=45
)

plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")

plt.title("Food Nutrition Clusters - PCA")

plt.colorbar(scatter, label="Cluster")

plt.grid(True)

plt.savefig("results/food_clusters_pca.png")
plt.show()


print("\n" + "=" * 50)
print("MACHINE LEARNING TRAINING COMPLETED!")
print("=" * 50)
