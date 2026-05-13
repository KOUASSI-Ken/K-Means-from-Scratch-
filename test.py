from K_means1 import K_Means
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.datasets import make_blobs

"""data = pd.read_csv('implémentation K_means/base3.csv')
X = data.values[:, [2, 3]]"""

X , y_true = make_blobs(n_samples=300, centers=4, cluster_std=1.5, random_state=42)


scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

"""
# Plusieurs runs → garder le meilleur
best_inertie = float('inf')
best_model = None

for _ in range(10):
    m = K_Means(k=4)
    m.fit(X_scaled)
    inertie = sum(np.sum((X_scaled[m.clusters == i] - m.centroides[i])**2) for i in range(4))
    if inertie < best_inertie:
        best_inertie = inertie
        best_model = m

model = best_model

# Débogage
print("Shape centroides :", model.centroides.shape)
print("Clusters uniques :", np.unique(model.clusters))
print("Distribution     :", np.bincount(model.clusters))

# Visualisation
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

centroides_originaux = scaler.inverse_transform(model.centroides)

axes[0].scatter(X[:, 0], X[:, 1], c=model.clusters, cmap='viridis', s=40, alpha=0.7)
axes[0].scatter(centroides_originaux[:, 0], centroides_originaux[:, 1],
                c='red', marker='X', s=200, zorder=5, label='Centroïdes')
axes[0].set_title("K-Means from scratch")
axes[0].set_xlabel("Age")
axes[0].set_ylabel("Salaire estimé")
axes[0].legend()

axes[1].scatter(X[:, 0], X[:, 1], color='gray', s=40, alpha=0.5)
axes[1].set_title("Données brutes (sans clustering)")
axes[1].set_xlabel("Age")
axes[1].set_ylabel("Salaire estimé")

plt.tight_layout()
plt.show()
"""
model = K_Means(k=4, max_iter=100)
model.fit(X)

labels = model.clusters
centroids = model.centroides

plt.scatter(X[:, 0], X[:, 1], c=labels, cmap='viridis')
plt.scatter(centroids[:, 0], centroids[:, 1], 
            color='red', marker='X', s=200)

plt.title("Résultat du K-Means")
plt.show()