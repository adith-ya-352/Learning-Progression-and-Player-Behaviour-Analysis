# Learning Progression and Player Behaviour Analysis
## MSc Data Science Dissertation 
### Student: Adithya Krishnamurthy | ID: 250145452

---

## Dataset

**UCI Student Performance Dataset** (Cortez & Silva, 2008)  
Source: https://doi.org/10.24432/C5TG7T  
Citation: Cortez, P., & Silva, A. M. G. (2008). Using data mining to predict secondary school student performance. *Proceedings of 5th Annual Future Business Technology Conference*, Porto, 5–12.

- 395 students (Mathematics course)
- 33 attributes including demographic, social, school, and grade variables
- Target: binary pass/fail (G3 ≥ 10)

---

## Reproduction Instructions

### 1. Requirements

Python 3.10 or above is required.

```bash
pip install -r requirements.txt
```

### 2. Run Scripts in Order

```bash
# Step 1: Preprocessing and feature engineering
python scripts/01_preprocess.py

# Step 2: Unsupervised clustering
python scripts/02_clustering.py

# Step 3: Supervised classification
python scripts/03_classification.py

# Step 4: EDA and remaining visualisations
python scripts/04_eda_visualisations.py
```

All figures are saved to `figures/` as JPEG files.  
Processed data and model outputs are saved to `outputs/`.

### 3. Random Seeds

All random seeds are fixed at `42` throughout to ensure full reproducibility.

---

## Directory Structure

```
repo/
├── data/
│   └── student_performance.csv          # UCI dataset (reproduced structure)
├── figures/
│   ├── figure1_grade_distribution.jpg
│   ├── figure2_studytime_failures.jpg
│   ├── figure3_cluster_validation.jpg
│   ├── figure4_pca_clusters.jpg
│   ├── figure5_confusion_matrix.jpg
│   ├── figure6_feature_importance.jpg
│   ├── figure7_model_comparison.jpg
│   └── figure8_g1_vs_g3_scatter.jpg
├── outputs/
│   ├── student_encoded.csv              # Encoded dataset with cluster labels
│   ├── X_cluster_scaled.csv            # Scaled clustering features
│   └── student_clustered.csv           # Dataset with cluster assignments
├── scripts/
│   ├── 01_preprocess.py                # Data preprocessing
│   ├── 02_clustering.py                # Clustering analysis
│   ├── 03_classification.py            # Supervised classification
│   └── 04_eda_visualisations.py        # EDA and remaining figures
├── requirements.txt
└── README.docx
```

---

## Key Results

| Model | Accuracy | F1-Score | AUC-ROC |
|---|---|---|---|
| Logistic Regression | 88.6% | 0.913 | 0.966 |
| Random Forest | 86.1% | 0.895 | 0.955 |
| Gradient Boosting | 87.3% | 0.898 | 0.956 |

**Top predictors**: G2 (0.4011), G1 (0.2867), failures (0.0754), absences (0.0323)

**Clustering**: Optimal k=2 (silhouette=0.1274, Davies-Bouldin=2.487)  
- Cluster 1 — High Achievers (n=261, pass rate=85.4%, mean G3=13.02)  
- Cluster 2 — At-Risk Learners (n=134, pass rate=16.4%, mean G3=5.72)

---

## Ethical Note

This project uses the publicly available UCI Student Performance Dataset, which was collected with institutional approval and does not contain personally identifiable information. No learner re-identification is possible from the published features.

