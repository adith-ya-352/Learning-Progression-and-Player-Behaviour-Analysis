"""
Script 01: Data Preprocessing and Feature Engineering
UCI Student Performance Dataset (Cortez & Silva, 2008)
Dataset DOI: https://doi.org/10.24432/C5TG7T
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
import os

# ── Configuration ──────────────────────────────────────────────────────
DATA_DIR = os.path.join(os.path.dirname(__file__), '..', 'data')
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), '..', 'outputs')
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── Load Data ──────────────────────────────────────────────────────────
df = pd.read_csv(os.path.join(DATA_DIR, 'student_performance.csv'))
print(f"Dataset loaded: {df.shape[0]} rows x {df.shape[1]} columns")

# ── Inspect Missing Values ─────────────────────────────────────────────
missing = df.isnull().sum()
print(f"\nMissing values:\n{missing[missing > 0]}")
print("No missing values found." if missing.sum() == 0 else "")

# ── Encode Categorical Features ────────────────────────────────────────
CATEGORICAL_COLS = [
    'school', 'sex', 'address', 'famsize', 'Pstatus',
    'Mjob', 'Fjob', 'reason', 'guardian', 'schoolsup',
    'famsup', 'paid', 'activities', 'nursery', 'higher',
    'internet', 'romantic'
]

le = LabelEncoder()
df_enc = df.copy()
for col in CATEGORICAL_COLS:
    df_enc[col] = le.fit_transform(df[col])
    print(f"  Encoded '{col}': {df[col].unique()}")

# ── Create Binary Target Variable ──────────────────────────────────────
# Pass = G3 >= 10 (out of 20), consistent with Portuguese grading system
df_enc['pass'] = (df_enc['G3'] >= 10).astype(int)
pass_rate = df_enc['pass'].mean()
print(f"\nTarget variable 'pass': {df_enc['pass'].sum()} pass ({pass_rate*100:.1f}%), "
      f"{(1 - pass_rate)*df_enc.shape[0]:.0f} fail ({(1-pass_rate)*100:.1f}%)")

# ── Outlier Detection (IQR Method) ─────────────────────────────────────
NUMERIC_COLS = ['age', 'absences', 'G1', 'G2', 'G3']
print("\nOutlier detection (IQR method, fence=1.5):")
for col in NUMERIC_COLS:
    Q1 = df_enc[col].quantile(0.25)
    Q3 = df_enc[col].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    n_outliers = ((df_enc[col] < lower) | (df_enc[col] > upper)).sum()
    print(f"  {col}: {n_outliers} outliers (lower={lower:.1f}, upper={upper:.1f})")

# ── Feature Set Definition ─────────────────────────────────────────────
# These 20 features are used for supervised classification
FEATURE_COLS = [
    'age', 'Medu', 'Fedu', 'traveltime', 'studytime', 'failures',
    'famrel', 'freetime', 'goout', 'Dalc', 'Walc', 'health',
    'absences', 'G1', 'G2', 'higher', 'internet', 'romantic',
    'sex', 'address'
]

# Clustering features: G1, G2, and behavioural/socio-economic variables
# (G3 excluded to avoid target leakage in clustering)
CLUSTER_FEATURE_COLS = [
    'G1', 'G2', 'studytime', 'failures', 'absences', 'goout',
    'Dalc', 'Walc', 'freetime', 'health', 'Medu', 'Fedu'
]

print(f"\nFeature set for classification: {len(FEATURE_COLS)} features")
print(f"Feature set for clustering: {len(CLUSTER_FEATURE_COLS)} features")

# ── Scale Features ─────────────────────────────────────────────────────
scaler = StandardScaler()
X_cluster = df_enc[CLUSTER_FEATURE_COLS].copy()
X_cluster_scaled = pd.DataFrame(
    scaler.fit_transform(X_cluster),
    columns=CLUSTER_FEATURE_COLS
)

# ── Save Processed Data ─────────────────────────────────────────────────
df_enc.to_csv(os.path.join(OUTPUT_DIR, 'student_encoded.csv'), index=False)
X_cluster_scaled.to_csv(os.path.join(OUTPUT_DIR, 'X_cluster_scaled.csv'), index=False)
print(f"\nSaved encoded dataset to outputs/student_encoded.csv")
print(f"Saved scaled clustering features to outputs/X_cluster_scaled.csv")

# ── Descriptive Statistics ─────────────────────────────────────────────
print("\nDescriptive Statistics (key variables):")
print(df[['G1', 'G2', 'G3', 'studytime', 'failures', 'absences']].describe().round(3))
