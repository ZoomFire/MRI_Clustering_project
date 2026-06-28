# MRI_Clustering_project
# 🧠 MRI Brain Image Clustering and Analysis

An unsupervised machine learning project for clustering MRI brain images using dimensionality reduction and multiple clustering algorithms. The project compares different clustering techniques and evaluates their performance using standard clustering validation metrics to identify meaningful anatomical patterns in MRI data.

---

## 📌 Project Overview

Medical imaging datasets often lack labeled data, making supervised learning difficult. This project leverages **unsupervised learning** to automatically group similar MRI brain scans based on extracted image features.

The workflow includes:

* MRI image preprocessing
* Feature extraction
* Principal Component Analysis (PCA)
* K-Means Clustering
* Hierarchical Clustering
* Gaussian Mixture Model (GMM)
* Cluster quality evaluation
* Risk level assignment
* Anomaly analysis

---

## 🚀 Features

* ✅ Automated MRI preprocessing pipeline
* ✅ Feature extraction from brain MRI images
* ✅ PCA-based dimensionality reduction
* ✅ Benchmarking of three clustering algorithms
* ✅ Cluster validation using multiple evaluation metrics
* ✅ MRI risk level categorization
* ✅ Anomaly score computation
* ✅ Visual comparison of clustering performance

---

# 🛠 Tech Stack

* Python
* NumPy
* Pandas
* OpenCV
* Scikit-learn
* Matplotlib
* Seaborn

---

# 📂 Dataset

**Dataset:** OASIS MRI Brain Dataset

The dataset contains MRI brain scans used for unsupervised clustering and structural pattern analysis.

---

# ⚙️ Methodology

## 1. Data Preprocessing

* Image loading
* Grayscale conversion
* Image normalization
* Noise reduction
* Feature extraction

---

## 2. Dimensionality Reduction

High-dimensional image features are transformed using:

* Principal Component Analysis (PCA)

Benefits:

* Reduces computational complexity
* Removes redundant information
* Improves cluster separability

---

## 3. Clustering Algorithms

The following clustering algorithms were implemented:

### K-Means

Partitions MRI images into K clusters by minimizing intra-cluster variance.

---

### Hierarchical Clustering

Creates a hierarchy of clusters using agglomerative clustering.

---

### Gaussian Mixture Model (GMM)

Uses probabilistic clustering where each MRI image belongs to clusters with different probabilities.

---

# 📊 Evaluation Metrics

Three clustering metrics were used.

| Model        | Silhouette Score | Davies-Bouldin Index | Calinski-Harabasz Score |
| ------------ | ---------------: | -------------------: | ----------------------: |
| K-Means      |       **0.4011** |           **0.9150** |             **59.7782** |
| Hierarchical |           0.3804 |               0.9476 |                 56.5142 |
| GMM          |       **0.4011** |           **0.9150** |             **59.7782** |

### Interpretation

* Higher **Silhouette Score** indicates better cluster separation.
* Lower **Davies-Bouldin Index** indicates more compact and well-separated clusters.
* Higher **Calinski-Harabasz Score** indicates better clustering performance.

**Best Performing Models:** **K-Means** and **Gaussian Mixture Model (GMM)**

---

# 📈 Model Agreement (Pseudo Accuracy)

| Model        | Agreement Accuracy |
| ------------ | -----------------: |
| K-Means      |          **1.000** |
| Hierarchical |              0.375 |
| GMM          |          **1.000** |

K-Means and GMM produced identical cluster assignments, indicating highly consistent clustering behavior.

---

# ⚠️ Risk Level Analysis

Each MRI scan is assigned a risk category based on:

* Intra-cluster distance
* Anomaly score
* Cluster membership

Possible risk levels:

* 🟢 Low
* 🟡 Medium
* 🔴 High

This enables quick identification of MRI scans that significantly deviate from normal cluster distributions.

---

# 📊 Sample Output

### Cluster Assignments

| MRI File      | KMeans | Hierarchical | GMM | Risk Level |
| ------------- | ------ | ------------ | --- | ---------- |
| OAS1_0002_MR1 | 1      | 2            | 1   | Medium     |
| OAS1_0003_MR1 | 1      | 2            | 1   | Low        |
| OAS1_0029_MR1 | 0      | 0            | 0   | Medium     |

---

### Risk Analysis

Each MRI scan includes:

* Cluster ID
* Intra-cluster distance
* Anomaly score
* Risk level

This assists in identifying structurally distinct MRI scans for further clinical investigation.

---

# 📂 Project Structure

```
MRI-Brain-Clustering/
│
├── dataset/
│   ├── MRI Images
│
├── outputs/
│   ├── Cluster_Assignments.csv
│   ├── Evaluation_Metrics.csv
│   ├── Risk_Level_Analysis.csv
│
├── notebooks/
│   └── MRI_Clustering.ipynb
│
├── src/
│   ├── preprocessing.py
│   ├── feature_extraction.py
│   ├── clustering.py
│   ├── evaluation.py
│   └── visualization.py
│
├── requirements.txt
├── README.md
└── LICENSE
```

---

# ▶️ Installation

Clone the repository:

```bash
git clone https://github.com/yourusername/MRI-Brain-Clustering.git
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the project:

```bash
python main.py
```

---

# 📌 Results

* Successfully clustered MRI brain images using unsupervised learning.
* Reduced feature dimensionality with PCA for efficient clustering.
* Benchmarked three clustering algorithms using standard evaluation metrics.
* Achieved the best clustering performance with **K-Means** and **GMM**, both obtaining a **Silhouette Score of 0.4011**, **Davies–Bouldin Index of 0.9150**, and **Calinski–Harabasz Score of 59.7782**.
* Generated risk-level labels based on anomaly scores and intra-cluster distances to support exploratory analysis of MRI brain scans.

---

# 🔮 Future Work

* Deep feature extraction using CNNs (ResNet, EfficientNet)
* Autoencoder-based unsupervised clustering
* DBSCAN and Spectral Clustering comparison
* Explainable AI (SHAP/LIME) integration
* Interactive Streamlit dashboard for MRI visualization
* Support for larger medical imaging datasets

---

# 👨‍💻 Author

**Siddhant Awasthi**

**M.Tech – Data Science & Engineering**

**Machine Learning | Computer Vision | Medical Image Analysis | Explainable AI**

---


