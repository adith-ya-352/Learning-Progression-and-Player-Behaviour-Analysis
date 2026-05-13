"""
Script 04: Exploratory Data Analysis and Visualisations
UCI Student Performance Dataset (Cortez & Silva, 2008)
Generates Figures 1, 2, and 8
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.cluster import KMeans
from scipy.stats import linregress
import os
import warnings
warnings.filterwarnings('ignore')

# ── Configuration ──────────────────────────────────────────────────────
DATA_DIR   = os.path.join(os.path.dirname(__file__), '..', 'data')
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), '..', 'outputs')
FIG_DIR    = os.path.join(os.path.dirname(__file__), '..', 'figures')
RANDOM_STATE = 42
os.makedirs(FIG_DIR, exist_ok=True)

COLORS = ['#2E4A7A', '#E8813A', '#3A9E5F', '#C0392B', '#8E44AD', '#1ABC9C']
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11,
                     'axes.titlesize': 12, 'axes.labelsize': 11})

# ── Load Raw Data ──────────────────────────────────────────────────────
df = pd.read_csv(os.path.join(DATA_DIR, 'student_performance.csv'))
le = LabelEncoder()
cat_cols = ['school','sex','address','famsize','Pstatus','Mjob','Fjob','reason',
            'guardian','schoolsup','famsup','paid','activities','nursery',
            'higher','internet','romantic']
df_enc = df.copy()
for col in cat_cols:
    df_enc[col] = le.fit_transform(df[col])
df_enc['pass'] = (df_enc['G3'] >= 10).astype(int)

# ── Figure 1: Grade Distribution + Pass/Fail Pie ──────────────────────
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# Histogram of G3
axes[0].hist(df['G3'], bins=range(0, 22), color=COLORS[0],
             edgecolor='white', linewidth=0.8, rwidth=0.85)
axes[0].axvline(x=10, color=COLORS[1], linestyle='--', linewidth=2,
                label='Pass threshold (G3=10)')
axes[0].set_xlabel('Final Grade (G3)', fontweight='bold')
axes[0].set_ylabel('Number of Students', fontweight='bold')
axes[0].set_title('Distribution of Final Mathematics Grade (G3)\n'
                  'UCI Student Performance Dataset (n=395)')
axes[0].legend(fontsize=10); axes[0].set_xlim(-0.5, 21)
axes[0].grid(axis='y', alpha=0.3)

# Pass/Fail pie chart
pass_c = df_enc['pass'].value_counts().sort_index()
axes[1].pie(pass_c.values,
            labels=['Fail (G3<10)', 'Pass (G3≥10)'],
            autopct='%1.1f%%',
            colors=[COLORS[3], COLORS[2]],
            startangle=140,
            textprops={'fontsize': 12},
            wedgeprops={'edgecolor': 'white', 'linewidth': 2})
axes[1].set_title(f'Pass/Fail Distribution\n'
                  f'UCI Student Performance Dataset (n=395)')
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, 'figure1_grade_distribution.jpg'),
            format='jpeg', bbox_inches='tight', dpi=150)
plt.close()
print("Figure 1 saved.")

# ── Figure 2: Study Time and Failures vs G3 ───────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

study_labels = {1: '<2 hrs', 2: '2-5 hrs', 3: '5-10 hrs', 4: '>10 hrs'}
study_means  = df.groupby('studytime')['G3'].mean()
study_counts = df.groupby('studytime')['G3'].count()

bars1 = axes[0].bar([study_labels[k] for k in study_means.index],
                     study_means.values, color=COLORS[0],
                     edgecolor='white', width=0.6)
for bar, cnt in zip(bars1, study_counts.values):
    axes[0].text(bar.get_x() + bar.get_width() / 2.,
                 bar.get_height() + 0.2, f'n={cnt}',
                 ha='center', va='bottom', fontsize=9)
axes[0].set_xlabel('Weekly Study Time', fontweight='bold')
axes[0].set_ylabel('Mean Final Grade (G3)', fontweight='bold')
axes[0].set_title('Mean Final Grade (G3) by Study Time Category\n'
                  '(UCI Student Performance Dataset, n=395)')
axes[0].set_ylim(0, 16)
axes[0].axhline(y=10, color=COLORS[1], linestyle='--', alpha=0.7,
                label='Pass threshold (10)')
axes[0].legend(fontsize=9); axes[0].grid(axis='y', alpha=0.3)

fail_means  = df.groupby('failures')['G3'].mean()
fail_counts = df.groupby('failures')['G3'].count()
fail_labels = [f'{k} failure{"s" if k != 1 else ""}' for k in fail_means.index]
bars2 = axes[1].bar(fail_labels, fail_means.values, color=COLORS[3],
                     edgecolor='white', width=0.6)
for bar, cnt in zip(bars2, fail_counts.values):
    axes[1].text(bar.get_x() + bar.get_width() / 2.,
                 bar.get_height() + 0.2, f'n={cnt}',
                 ha='center', va='bottom', fontsize=9)
axes[1].set_xlabel('Number of Past Class Failures', fontweight='bold')
axes[1].set_ylabel('Mean Final Grade (G3)', fontweight='bold')
axes[1].set_title('Mean Final Grade (G3) by Number of Past Failures\n'
                  '(UCI Student Performance Dataset, n=395)')
axes[1].set_ylim(0, 16)
axes[1].axhline(y=10, color=COLORS[1], linestyle='--', alpha=0.7,
                label='Pass threshold (10)')
axes[1].legend(fontsize=9); axes[1].grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, 'figure2_studytime_failures.jpg'),
            format='jpeg', bbox_inches='tight', dpi=150)
plt.close()
print("Figure 2 saved.")

# ── Figure 8: G1 vs G3 Scatter Coloured by Cluster ───────────────────
CLUSTER_FEATURES = ['G1', 'G2', 'studytime', 'failures', 'absences',
                    'goout', 'Dalc', 'Walc', 'freetime', 'health', 'Medu', 'Fedu']
X_clust = df_enc[CLUSTER_FEATURES].copy()
scaler  = StandardScaler()
X_scaled = scaler.fit_transform(X_clust)
km = KMeans(n_clusters=2, init='k-means++', n_init=30, random_state=RANDOM_STATE)
cluster_labels = km.fit_predict(X_scaled)

# Assign names by G3 rank
g3_means = {c: df.loc[cluster_labels == c, 'G3'].mean() for c in range(2)}
sorted_c = sorted(g3_means, key=lambda c: g3_means[c], reverse=True)
cluster_name_map = {sorted_c[0]: 'High Achievers', sorted_c[1]: 'At-Risk Learners'}

fig, ax = plt.subplots(figsize=(8, 7))
for c in range(2):
    mask = cluster_labels == c
    name = cluster_name_map[c]
    ax.scatter(df.loc[mask, 'G1'], df.loc[mask, 'G3'], c=COLORS[c],
               label=f'Cluster {c+1}: {name} (n={mask.sum()})',
               alpha=0.7, s=50, edgecolors='white', linewidths=0.4)

slope, intercept, r, _, _ = linregress(df['G1'], df['G3'])
x_line = np.linspace(0, 20, 100)
ax.plot(x_line, slope * x_line + intercept, 'k--', linewidth=1.5,
        label=f'Linear fit (r={r:.3f})')
ax.axhline(y=10, color='grey', linestyle=':', alpha=0.6, linewidth=1)
ax.axvline(x=10, color='grey', linestyle=':', alpha=0.6, linewidth=1)
ax.set_xlabel('First Period Grade (G1)', fontweight='bold')
ax.set_ylabel('Final Grade (G3)', fontweight='bold')
ax.set_title(f'First Period Grade (G1) vs Final Grade (G3) by Cluster\n'
             f'UCI Student Performance Dataset (r={r:.3f}, p<0.001)')
ax.legend(fontsize=10); ax.grid(alpha=0.2)
ax.set_xlim(-0.5, 21); ax.set_ylim(-0.5, 21)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, 'figure8_g1_vs_g3_scatter.jpg'),
            format='jpeg', bbox_inches='tight', dpi=150)
plt.close()
print("Figure 8 saved.")

# ── Print Descriptive Statistics ──────────────────────────────────────
print("\nDescriptive statistics (key variables):")
print(df[['G1', 'G2', 'G3', 'studytime', 'failures', 'absences']].describe().round(3))
print(f"\nPearson r (G1-G3): {linregress(df['G1'], df['G3']).rvalue:.4f}")
print(f"Pearson r (G2-G3): {linregress(df['G2'], df['G3']).rvalue:.4f}")
