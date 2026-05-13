"""
Script 03: Supervised Classification — Outcome Prediction
UCI Student Performance Dataset (Cortez & Silva, 2008)
Models: Logistic Regression, Random Forest, Gradient Boosting
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (train_test_split, StratifiedKFold,
                                     cross_val_score, RandomizedSearchCV)
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, roc_auc_score, confusion_matrix,
                              classification_report)
import os
import warnings
warnings.filterwarnings('ignore')

# ── Configuration ──────────────────────────────────────────────────────
OUTPUT_DIR   = os.path.join(os.path.dirname(__file__), '..', 'outputs')
FIG_DIR      = os.path.join(os.path.dirname(__file__), '..', 'figures')
MODELS_DIR   = os.path.join(os.path.dirname(__file__), '..', 'models')
RANDOM_STATE = 42
os.makedirs(MODELS_DIR, exist_ok=True)

COLORS = ['#2E4A7A', '#E8813A', '#3A9E5F', '#C0392B']
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11,
                     'axes.titlesize': 12, 'axes.labelsize': 11})

# ── Load Data ──────────────────────────────────────────────────────────
df_enc = pd.read_csv(os.path.join(OUTPUT_DIR, 'student_encoded.csv'))

FEATURE_COLS = [
    'age', 'Medu', 'Fedu', 'traveltime', 'studytime', 'failures',
    'famrel', 'freetime', 'goout', 'Dalc', 'Walc', 'health',
    'absences', 'G1', 'G2', 'higher', 'internet', 'romantic',
    'sex', 'address'
]
X = df_enc[FEATURE_COLS].copy()
y = df_enc['pass']
print(f"Feature matrix: {X.shape}, Target: {y.value_counts().to_dict()}")

# ── Train-Test Split (stratified) ──────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE)
print(f"Train: {len(X_train)}, Test: {len(X_test)}")
print(f"Train pass rate: {y_train.mean():.3f}, Test pass rate: {y_test.mean():.3f}")

# ── Feature Scaling ─────────────────────────────────────────────────────
scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

# ── Define Models ──────────────────────────────────────────────────────
models = {
    'Logistic Regression': LogisticRegression(
        C=1.0, max_iter=1000, random_state=RANDOM_STATE),
    'Random Forest': RandomForestClassifier(
        n_estimators=300, max_depth=12, min_samples_leaf=3,
        random_state=RANDOM_STATE, n_jobs=-1),
    'Gradient Boosting': GradientBoostingClassifier(
        n_estimators=200, learning_rate=0.05, max_depth=4,
        random_state=RANDOM_STATE),
}

# ── 5-Fold Cross-Validation on Training Set ────────────────────────────
cv5 = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
print("\n5-Fold Stratified Cross-Validation (training set):")
for name, model in models.items():
    cv_acc = cross_val_score(model, X_train_sc, y_train, cv=cv5,
                             scoring='accuracy', n_jobs=-1)
    cv_f1  = cross_val_score(model, X_train_sc, y_train, cv=cv5,
                             scoring='f1', n_jobs=-1)
    print(f"  {name}: CV Accuracy={cv_acc.mean():.4f} ±{cv_acc.std():.4f}, "
          f"CV F1={cv_f1.mean():.4f} ±{cv_f1.std():.4f}")

# ── Fit Models and Evaluate on Test Set ────────────────────────────────
results = {}
print("\nTest Set Evaluation:")
print(f"{'Model':<25} {'Accuracy':>10} {'Precision':>10} {'Recall':>10} "
      f"{'F1':>10} {'AUC-ROC':>10}")
print("-" * 78)
for name, model in models.items():
    model.fit(X_train_sc, y_train)
    preds = model.predict(X_test_sc)
    proba = model.predict_proba(X_test_sc)[:, 1]
    results[name] = {
        'preds': preds, 'proba': proba,
        'accuracy':  accuracy_score(y_test, preds),
        'precision': precision_score(y_test, preds),
        'recall':    recall_score(y_test, preds),
        'f1':        f1_score(y_test, preds),
        'auc':       roc_auc_score(y_test, proba),
    }
    r = results[name]
    print(f"{name:<25} {r['accuracy']:>10.4f} {r['precision']:>10.4f} "
          f"{r['recall']:>10.4f} {r['f1']:>10.4f} {r['auc']:>10.4f}")

# ── Detailed Report: Random Forest ─────────────────────────────────────
print("\nClassification Report — Random Forest:")
print(classification_report(y_test, results['Random Forest']['preds'],
                             target_names=['Fail (G3<10)', 'Pass (G3≥10)']))

cm_rf = confusion_matrix(y_test, results['Random Forest']['preds'])
print(f"Confusion Matrix (Random Forest):\n{cm_rf}")
print(f"  TP={cm_rf[1,1]}, FN={cm_rf[1,0]}, TN={cm_rf[0,0]}, FP={cm_rf[0,1]}")

# ── Figure 5: Confusion Matrix ─────────────────────────────────────────
fig, ax = plt.subplots(figsize=(7, 6))
im = ax.imshow(cm_rf, interpolation='nearest', cmap=plt.cm.Blues)
plt.colorbar(im, ax=ax)
classes = ['Fail (G3<10)', 'Pass (G3≥10)']
tick_marks = np.arange(len(classes))
ax.set_xticks(tick_marks); ax.set_yticks(tick_marks)
ax.set_xticklabels(classes, fontsize=11)
ax.set_yticklabels(classes, fontsize=11)
thresh = cm_rf.max() / 2.
for i in range(cm_rf.shape[0]):
    for j in range(cm_rf.shape[1]):
        ax.text(j, i, str(cm_rf[i, j]), ha='center', va='center',
                fontsize=20, fontweight='bold',
                color='white' if cm_rf[i, j] > thresh else 'black')
ax.set_ylabel('True Label', fontweight='bold', fontsize=12)
ax.set_xlabel('Predicted Label', fontweight='bold', fontsize=12)
ax.set_title(f'Confusion Matrix — Random Forest Classifier\n'
             f'UCI Student Performance Dataset (Test Set, n={len(y_test)})')
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, 'figure5_confusion_matrix.jpg'),
            format='jpeg', bbox_inches='tight', dpi=150)
plt.close()
print("\nFigure 5 saved.")

# ── Figure 6: Feature Importance ──────────────────────────────────────
rf_model = models['Random Forest']
fi = pd.Series(rf_model.feature_importances_,
               index=FEATURE_COLS).sort_values(ascending=True)
q75 = fi.quantile(0.75); q50 = fi.quantile(0.5)
col_map = [COLORS[0] if v >= q75 else COLORS[2] if v >= q50 else '#AABDD6'
           for v in fi.values]

fig, ax = plt.subplots(figsize=(9, 7))
bars = ax.barh(fi.index, fi.values, color=col_map, edgecolor='white', linewidth=0.5)
for bar, val in zip(bars, fi.values):
    ax.text(bar.get_width() + 0.001, bar.get_y() + bar.get_height() / 2,
            f'{val:.4f}', va='center', fontsize=9)
ax.set_xlabel('Mean Decrease in Impurity (Feature Importance)', fontweight='bold')
ax.set_title('Random Forest Feature Importance Ranking\n'
             'UCI Student Performance Dataset')
ax.grid(axis='x', alpha=0.3)
ax.set_xlim(0, fi.max() * 1.15)
lp = [mpatches.Patch(color=COLORS[0], label='Top quartile (≥75th percentile)'),
      mpatches.Patch(color=COLORS[2], label='Second quartile (50–75th)'),
      mpatches.Patch(color='#AABDD6', label='Lower half (<50th percentile)')]
ax.legend(handles=lp, loc='lower right', fontsize=9)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, 'figure6_feature_importance.jpg'),
            format='jpeg', bbox_inches='tight', dpi=150)
plt.close()
print("Figure 6 saved.")

# ── Figure 7: Model Comparison Bar Chart ──────────────────────────────
metric_names = ['Accuracy', 'F1-Score', 'AUC-ROC']
model_labels  = ['Logistic\nRegression', 'Random\nForest', 'Gradient\nBoosting']
metric_keys   = ['accuracy', 'f1', 'auc']
model_keys    = ['Logistic Regression', 'Random Forest', 'Gradient Boosting']

x = np.arange(len(model_labels)); w = 0.25
fig, ax = plt.subplots(figsize=(10, 6))
for mi, (metric, key) in enumerate(zip(metric_names, metric_keys)):
    vals = [results[m][key] for m in model_keys]
    bars_m = ax.bar(x + (mi - 1) * w, vals, w, label=metric,
                    color=COLORS[mi], edgecolor='white')
    for b in bars_m:
        ax.text(b.get_x() + b.get_width() / 2., b.get_height() + 0.005,
                f'{b.get_height():.3f}', ha='center', va='bottom',
                fontsize=9, fontweight='bold')
ax.set_xlabel('Classification Model', fontweight='bold')
ax.set_ylabel('Score', fontweight='bold')
ax.set_title('Supervised Model Performance Comparison\n'
             'UCI Student Performance Dataset (Test Set, n=79)')
ax.set_xticks(x); ax.set_xticklabels(model_labels, fontsize=11)
ax.set_ylim(0.5, 1.05); ax.legend(fontsize=11); ax.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, 'figure7_model_comparison.jpg'),
            format='jpeg', bbox_inches='tight', dpi=150)
plt.close()
print("Figure 7 saved.")

print("\nAll classification results computed and figures saved.")
