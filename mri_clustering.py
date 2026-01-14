# MRI FEATURE CLUSTERING WITH EVALUATION, ANOMALY & RISK LEVEL
import os
import numpy as np
import pandas as pd
import nibabel as nib
import matplotlib.pyplot as plt
import seaborn as sns

from skimage.feature import graycomatrix, graycoprops
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from sklearn.decomposition import PCA
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score
)
from scipy.spatial.distance import cdist
from sklearn.metrics import accuracy_score


# 1. FEATURE EXTRACTION FUNCTIONS

def intensity_features(volume):
    voxels = volume[volume > 0]
    mean = np.mean(voxels)
    std = np.std(voxels)
    skew = np.mean((voxels - mean) ** 3) / (std ** 3)
    kurtosis = np.mean((voxels - mean) ** 4) / (std ** 4)
    return [mean, std, skew, kurtosis]


def texture_features(volume):
    mid_slice = volume[:, :, volume.shape[2] // 2]
    mid_slice = (mid_slice - mid_slice.min()) / (mid_slice.max() + 1e-8)
    mid_slice = (mid_slice * 255).astype(np.uint8)

    glcm = graycomatrix(mid_slice, [1], [0], 256, symmetric=True, normed=True)
    return [
        graycoprops(glcm, 'contrast')[0, 0],
        graycoprops(glcm, 'homogeneity')[0, 0],
        graycoprops(glcm, 'energy')[0, 0],
        graycoprops(glcm, 'correlation')[0, 0]
    ]


def tissue_ratios(volume):
    total = np.sum(volume > 0)
    gray = np.sum((volume > 40) & (volume <= 120))
    white = np.sum(volume > 120)
    return [gray / total, white / total]

# 2. LOAD MRI DATA

DATA_DIR = "data"
img_files = [f for f in os.listdir(DATA_DIR) if f.endswith(".img")]

print("\n" + "=" * 60)
print("MRI FEATURE CLUSTERING PIPELINE")
print("=" * 60)
print(f"Total MRI files found: {len(img_files)}")

if len(img_files) < 2:
    raise ValueError("At least 2 MRI files are required")


# 3. FEATURE EXTRACTION

features_list = []
mri_names = []

for file in img_files:
    volume = nib.load(os.path.join(DATA_DIR, file)).get_fdata()
    if volume.ndim == 4:
        volume = volume[:, :, :, 0]

    print(f"Processing {file} | Shape: {volume.shape}")

    features = (
        intensity_features(volume)
        + texture_features(volume)
        + tissue_ratios(volume)
    )

    features_list.append(features)
    mri_names.append(file)

# 4. FEATURE DATAFRAME

columns = [
    "Mean", "Std", "Skewness", "Kurtosis",
    "Contrast", "Homogeneity", "Energy", "Correlation",
    "Gray_Ratio", "White_Ratio"
]

df = pd.DataFrame(features_list, columns=columns)
df["MRI_File"] = mri_names

print("\nFEATURE EXTRACTION SUMMARY")
print(df.round(4))


# 5. FEATURE SCALING
scaler = StandardScaler()
X_scaled = scaler.fit_transform(df[columns])

# 6. CLUSTERING
n_clusters = min(3, len(df))
print(f"\nNumber of clusters used: {n_clusters}")

kmeans = KMeans(n_clusters=n_clusters, random_state=42)
df["KMeans"] = kmeans.fit_predict(X_scaled)

hier = AgglomerativeClustering(n_clusters=n_clusters)
df["Hierarchical"] = hier.fit_predict(X_scaled)

gmm = GaussianMixture(n_components=n_clusters, random_state=42)
df["GMM"] = gmm.fit_predict(X_scaled)

# 7. EVALUATION METRICS
metrics_df = pd.DataFrame({
    "Model": ["K-Means", "Hierarchical", "GMM"],
    "Silhouette": [
        silhouette_score(X_scaled, df["KMeans"]),
        silhouette_score(X_scaled, df["Hierarchical"]),
        silhouette_score(X_scaled, df["GMM"])
    ],
    "Davies-Bouldin": [
        davies_bouldin_score(X_scaled, df["KMeans"]),
        davies_bouldin_score(X_scaled, df["Hierarchical"]),
        davies_bouldin_score(X_scaled, df["GMM"])
    ],
    "Calinski-Harabasz": [
        calinski_harabasz_score(X_scaled, df["KMeans"]),
        calinski_harabasz_score(X_scaled, df["Hierarchical"]),
        calinski_harabasz_score(X_scaled, df["GMM"])
    ]
})

print("\n" + "=" * 60)
print("EVALUATION METRICS")
print("=" * 60)
print(metrics_df.round(4))

# 11. PSEUDO ACCURACY (MODEL AGREEMENT)
# Treat K-Means as reference clustering
acc_kmeans = 1.0  # Self agreement
acc_hier = accuracy_score(df["KMeans"], df["Hierarchical"])
acc_gmm = accuracy_score(df["KMeans"], df["GMM"])

accuracy_df = pd.DataFrame({
    "Model": ["K-Means", "Hierarchical", "GMM"],
    "Agreement_Accuracy": [acc_kmeans, acc_hier, acc_gmm]
})

print("\n" + "=" * 60)
print("MODEL AGREEMENT (PSEUDO ACCURACY)")
print("=" * 60)
print(accuracy_df.round(4))

# 8. INTRA-CLUSTER DISTANCE & ANOMALY SCORE
centroids = kmeans.cluster_centers_
intra_distances = []

for i, x in enumerate(X_scaled):
    cluster_id = df.loc[i, "KMeans"]
    dist = np.linalg.norm(x - centroids[cluster_id])
    intra_distances.append(dist)

df["Intra_Cluster_Distance"] = intra_distances

min_d = df["Intra_Cluster_Distance"].min()
max_d = df["Intra_Cluster_Distance"].max()

df["Anomaly_Score"] = (
    (df["Intra_Cluster_Distance"] - min_d) /
    (max_d - min_d + 1e-8)
)
# 9. RISK LEVEL MAPPING

def assign_risk(score):
    if score < 0.33:
        return "Low"
    elif score < 0.66:
        return "Medium"
    else:
        return "High"

df["Risk_Level"] = df["Anomaly_Score"].apply(assign_risk)

print("\n" + "=" * 60)
print("RISK LEVEL ANALYSIS")
print("=" * 60)
print(df[[
    "MRI_File",
    "KMeans",
    "Intra_Cluster_Distance",
    "Anomaly_Score",
    "Risk_Level"
]].round(4))

# 10. VISUALIZATION

# Model comparison chart
metrics_df.set_index("Model").plot(kind="bar", figsize=(10, 6))
plt.title("Comparison of Clustering Models")
plt.ylabel("Metric Value")
plt.grid(axis="y")
plt.tight_layout()
plt.show()

# PCA Visualization
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

plt.figure(figsize=(8, 6))
sns.scatterplot(
    x=X_pca[:, 0],
    y=X_pca[:, 1],
    hue=df["KMeans"],
    palette="Set1",
    s=120
)
plt.title("MRI Clustering (PCA Projection)")
plt.tight_layout()
plt.show()

# Risk distribution
plt.figure(figsize=(6, 4))
sns.countplot(
    x="Risk_Level",
    hue="Risk_Level",
    data=df,
    order=["Low", "Medium", "High"],
    palette=["green", "orange", "red"],
    legend=False
)

plt.title("Risk Level Distribution")
plt.tight_layout()
plt.show()
# 12. AGREEMENT ACCURACY BAR PLOT


plt.figure(figsize=(8, 5))
sns.barplot(
    x="Model",
    y="Agreement_Accuracy",
    hue="Model",          # <-- ADD THIS
    data=accuracy_df,
    palette="Blues_d",
    legend=False          # <-- REMOVE EXTRA LEGEND
)

plt.ylim(0, 1)
plt.title("Model Agreement Accuracy (Clustering Comparison)")
plt.ylabel("Agreement Accuracy")
plt.xlabel("Clustering Model")
plt.tight_layout()
plt.show()

# 11. FINAL OUTPUT

print("\n" + "=" * 60)
print("FINAL CLUSTER ASSIGNMENTS")
print("=" * 60)
print(df[["MRI_File", "KMeans", "Hierarchical", "GMM", "Risk_Level"]])
