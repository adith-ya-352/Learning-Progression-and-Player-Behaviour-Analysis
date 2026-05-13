"""
Script 02: Unsupervised Clustering Analysis
UCI Student Performance Dataset (Cortez & Silva, 2008)
Algorithms: K-Means, Agglomerative Hierarchical Clustering, DBSCAN
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, davies_bouldin_score
from scipy.cluster.hierarchy import dendrogram, linkage
import os
import warnings
warnings.filterwarnings('ignore')

# ── Configuration ──────────────────────────────────────────────────────
DATA_DIR   = os.path.join(os.path.dirname(__file__), '..', 'data')
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), '..', 'outputs')
FIG_DIR    = os.path.join(os.path.dirname(__file__), '..', 'figures')
RANDOM_STATE = 42
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

COLORS = ['#2E4A7A', '#E8813A', '#3A9E5F', '#C0392B', '#8E44AD', '#1ABC9C']
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11,
                     'axes.titlesize': 12, 'axes.labelsize': 11})

# ── Load Processed Data ────────────────────────────────────────────────
df_enc = pd.read_csv(os.path.join(OUTPUT_DIR, 'student_encoded.csv'))

# ── Feature Setup ──────────────────────────────────────────────────────
CLUSTER_FEATURES = [
    'G1', 'G2', 'studytime', 'failures', 'absences', 'goout',
    'Dalc', 'Walc', 'freetime', 'health', 'Medu', 'Fedu'
]

X_clust = df_enc[CLUSTER_FEATURES].copy()
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_clust)

# ── K-Means: Evaluate k=2 to k=8 ──────────────────────────────────────
k_range = range(2, 9)
silhouette_scores, db_scores, inertia_vals = [], [], []

print("K-Means validation metrics:")
print(f"{'k':>5} {'Silhouette':>12} {'Davies-Bouldin':>16} {'Inertia':>12}")
print("-" * 48)
for k in k_range:
    km = KMeans(n_clusters=k, init='k-means++', n_init=30, random_state=RANDOM_STATE)
    labels = km.fit_predict(X_scaled)
    sil = silhouette_score(X_scaled, labels)
    db  = davies_bouldin_score(X_scaled, labels)
    silhouette_scores.append(sil)
    db_scores.append(db)
    inertia_vals.append(km.inertia_)
    print(f"{k:>5} {sil:>12.4f} {db:>16.4f} {km.inertia_:>12.2f}")

best_k_idx = silhouette_scores.index(max(silhouette_scores))
best_k     = list(k_range)[best_k_idx]
print(f"\nOptimal k (max silhouette): k={best_k}, "
      f"silhouette={max(silhouette_scores):.4f}, "
      f"DB={db_scores[best_k_idx]:.4f}")

# ── Final K-Means Model ────────────────────────────────────────────────
km_final = KMeans(n_clusters=best_k, init='k-means++', n_init=30,
                  random_state=RANDOM_STATE)
cluster_labels = km_final.fit_predict(X_scaled)
df_enc['cluster'] = cluster_labels

print("\nCluster profiles:")
df_orig = pd.read_csv(os.path.join(DATA_DIR, 'student_performance.csv'))
cluster_names = {}
cluster_g3 = {}
for c in range(best_k):
    mask = df_enc['cluster'] == c
    sub = df_orig.loc[mask]
    cluster_g3[c] = sub['G3'].mean()

sorted_by_g3 = sorted(cluster_g3.keys(), key=lambda c: cluster_g3[c], reverse=True)
name_list = ['High Achievers', 'At-Risk Learners'] if best_k == 2 else \
            ['High Achievers', 'Above-Average Performers',
             'Below-Average Performers', 'At-Risk Learners']
for rank, c in enumerate(sorted_by_g3):
    cluster_names[c] = name_list[min(rank, len(name_list)-1)]

for c in range(best_k):
    mask = df_enc['cluster'] == c
    sub = df_orig.loc[mask]
    print(f"\n  Cluster {c+1} — {cluster_names[c]} (n={mask.sum()}):")
    print(f"    G1={sub['G1'].mean():.2f}  G2={sub['G2'].mean():.2f}  "
          f"G3={sub['G3'].mean():.2f}  pass_rate={(sub['G3']>=10).mean():.3f}")
    print(f"    studytime={sub['studytime'].mean():.2f}  "
          f"failures={sub['failures'].mean():.2f}  absences={sub['absences'].mean():.2f}")

# ── Agglomerative Hierarchical Clustering ─────────────────────────────
print(f"\nAgglomerative clustering (Ward linkage, k={best_k}):")
agg = AgglomerativeClustering(n_clusters=best_k, linkage='ward')
agg_labels = agg.fit_predict(X_scaled)
agg_sil = silhouette_score(X_scaled, agg_labels)
agg_db  = davies_bouldin_score(X_scaled, agg_labels)
print(f"  Silhouette={agg_sil:.4f}, Davies-Bouldin={agg_db:.4f}")

# ── DBSCAN ────────────────────────────────────────────────────────────
print("\nDBSCAN clustering:")
# Heuristic: eps from k-distance plot with k = 2*n_features
k_dist = 2 * len(CLUSTER_FEATURES)
from sklearn.neighbors import NearestNeighbors
nbrs = NearestNeighbors(n_neighbors=k_dist).fit(X_scaled)
distances, _ = nbrs.kneighbors(X_scaled)
kth_dist = np.sort(distances[:, k_dist-1])[::-1]
eps_val = float(np.percentile(kth_dist, 90))  # knee heuristic
db_scan = DBSCAN(eps=eps_val, min_samples=k_dist)
dbscan_labels = db_scan.fit_predict(X_scaled)
n_clusters_dbscan = len(set(dbscan_labels)) - (1 if -1 in dbscan_labels else 0)
n_noise = (dbscan_labels == -1).sum()
print(f"  eps={eps_val:.3f}, min_samples={k_dist}")
print(f"  Clusters found: {n_clusters_dbscan}, Noise points: {n_noise} "
      f"({n_noise/len(dbscan_labels)*100:.1f}%)")

# ── Figure 3: Cluster Validation ──────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

axes[0].plot(list(k_range), silhouette_scores, 'o-', color=COLORS[0],
             linewidth=2, markersize=8)
axes[0].axvline(x=best_k, color=COLORS[1], linestyle='--', label=f'Optimal k={best_k}')
for k, s in zip(k_range, silhouette_scores):
    axes[0].annotate(f'{s:.3f}', (k, s), textcoords='offset points',
                     xytext=(0, 8), ha='center', fontsize=9)
axes[0].set_xlabel('Number of Clusters (k)', fontweight='bold')
axes[0].set_ylabel('Silhouette Score', fontweight='bold')
axes[0].set_title('Silhouette Score vs. k\n(K-Means, UCI Dataset)')
axes[0].legend(); axes[0].grid(alpha=0.3)

axes[1].plot(list(k_range), db_scores, 's-', color=COLORS[2],
             linewidth=2, markersize=8)
best_db_k = list(k_range)[db_scores.index(min(db_scores))]
axes[1].axvline(x=best_db_k, color=COLORS[1], linestyle='--', label=f'Min DB k={best_db_k}')
for k, d in zip(k_range, db_scores):
    axes[1].annotate(f'{d:.3f}', (k, d), textcoords='offset points',
                     xytext=(0, 8), ha='center', fontsize=9)
axes[1].set_xlabel('Number of Clusters (k)', fontweight='bold')
axes[1].set_ylabel('Davies-Bouldin Index', fontweight='bold')
axes[1].set_title('Davies-Bouldin Index vs. k\n(K-Means, UCI Dataset)')
axes[1].legend(); axes[1].grid(alpha=0.3)

axes[2].plot(list(k_range), inertia_vals, '^-', color=COLORS[4],
             linewidth=2, markersize=8)
axes[2].set_xlabel('Number of Clusters (k)', fontweight='bold')
axes[2].set_ylabel('Inertia (WCSS)', fontweight='bold')
axes[2].set_title('Elbow Method: Inertia vs. k\n(K-Means, UCI Dataset)')
axes[2].grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, 'figure3_cluster_validation.jpg'),
            format='jpeg', bbox_inches='tight', dpi=150)
plt.close()
print("\nFigure 3 saved.")

# ── Figure 4: PCA Visualisation ────────────────────────────────────────
pca = PCA(n_components=2, random_state=RANDOM_STATE)
X_pca = pca.fit_transform(X_scaled)
exp_var = pca.explained_variance_ratio_

fig, ax = plt.subplots(figsize=(9, 7))
for c in range(best_k):
    mask = cluster_labels == c
    name = cluster_names.get(c, f'Cluster {c+1}')
    ax.scatter(X_pca[mask, 0], X_pca[mask, 1], c=COLORS[c],
               label=f'Cluster {c+1}: {name} (n={mask.sum()})',
               alpha=0.7, s=60, edgecolors='white', linewidths=0.5)
ax.set_xlabel(f'PC1 ({exp_var[0]*100:.1f}% variance)', fontweight='bold')
ax.set_ylabel(f'PC2 ({exp_var[1]*100:.1f}% variance)', fontweight='bold')
ax.set_title(f'PCA Visualisation of K-Means Clusters (k={best_k})\n'
             f'UCI Student Performance Dataset (n=395)')
ax.legend(loc='upper right', framealpha=0.9, fontsize=10)
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, 'figure4_pca_clusters.jpg'),
            format='jpeg', bbox_inches='tight', dpi=150)
plt.close()
print("Figure 4 saved.")

# ── Save cluster assignments ────────────────────────────────────────────
df_enc.to_csv(os.path.join(OUTPUT_DIR, 'student_clustered.csv'), index=False)
print("Cluster assignments saved to outputs/student_clustered.csv")
