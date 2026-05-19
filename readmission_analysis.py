"""
============================================================
Patient 30-Day Readmission Risk Analysis
Healthcare Analytics & Predictive Insights
Author: Antoine Wagdi | Dubai, UAE
============================================================
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.preprocessing import LabelEncoder
import warnings
warnings.filterwarnings('ignore')

sns.set_theme(style="whitegrid")
COLORS = ["#2ecc71","#e74c3c","#3498db","#f39c12","#9b59b6","#1abc9c","#e67e22","#34495e"]
OUT = '/home/claude/portfolio/project5_readmission/'
import os; os.makedirs(OUT, exist_ok=True)

# ── Load Data ──────────────────────────────────────────────
df = pd.read_csv('/home/claude/patient_readmission.csv')
print(f"✅ Dataset: {len(df)} patients | Readmission rate: {df['readmitted_30days'].mean()*100:.1f}%")

# ══════════════════════════════════════════════════════════
# FIGURE 1 — Readmission Rate by Diagnosis
# ══════════════════════════════════════════════════════════
readm_diag = df.groupby('diagnosis')['readmitted_30days'].mean().sort_values(ascending=True) * 100

fig, ax = plt.subplots(figsize=(11, 5))
bars = ax.barh(readm_diag.index, readm_diag.values,
               color=COLORS[:len(readm_diag)], edgecolor='white', height=0.55)
ax.bar_label(bars, fmt='%.1f%%', padding=6, fontsize=11, fontweight='bold')
ax.set_title('30-Day Readmission Rate by Diagnosis', fontsize=14, fontweight='bold', pad=15)
ax.set_xlabel('Readmission Rate (%)', fontsize=12)
ax.set_xlim(0, readm_diag.max() * 1.2)
ax.axvline(df['readmitted_30days'].mean()*100, color='black',
           linestyle='--', linewidth=1.5, label=f'Overall avg: {df["readmitted_30days"].mean()*100:.1f}%')
ax.legend(fontsize=10)
plt.tight_layout()
plt.savefig(OUT+'r1_by_diagnosis.png', dpi=150)
plt.close()
print("✅ Chart 1 saved")

# ══════════════════════════════════════════════════════════
# FIGURE 2 — Readmission Rate by Age Group
# ══════════════════════════════════════════════════════════
df['age_group'] = pd.cut(df['age'], bins=[29,40,50,60,70,85],
                          labels=['30-40','41-50','51-60','61-70','71-85'])
age_readm = df.groupby('age_group')['readmitted_30days'].mean() * 100

fig, ax = plt.subplots(figsize=(10, 5))
bars = ax.bar(age_readm.index.astype(str), age_readm.values,
              color=COLORS, edgecolor='white', width=0.55)
ax.bar_label(bars, fmt='%.1f%%', padding=4, fontsize=11, fontweight='bold')
ax.set_title('30-Day Readmission Rate by Age Group', fontsize=14, fontweight='bold', pad=15)
ax.set_xlabel('Age Group', fontsize=12)
ax.set_ylabel('Readmission Rate (%)', fontsize=12)
ax.set_ylim(0, age_readm.max() * 1.2)
plt.tight_layout()
plt.savefig(OUT+'r2_by_age.png', dpi=150)
plt.close()
print("✅ Chart 2 saved")

# ══════════════════════════════════════════════════════════
# FIGURE 3 — Length of Stay vs Readmission
# ══════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(12, 5))
readm_0 = df[df['readmitted_30days']==0]['length_of_stay']
readm_1 = df[df['readmitted_30days']==1]['length_of_stay']
ax.hist(readm_0, bins=20, alpha=0.6, color=COLORS[0], label='Not Readmitted', edgecolor='white')
ax.hist(readm_1, bins=20, alpha=0.6, color=COLORS[1], label='Readmitted', edgecolor='white')
ax.set_title('Length of Stay Distribution — Readmitted vs Not Readmitted',
             fontsize=14, fontweight='bold', pad=15)
ax.set_xlabel('Length of Stay (days)', fontsize=12)
ax.set_ylabel('Number of Patients', fontsize=12)
ax.legend(fontsize=11)
ax.axvline(readm_0.mean(), color=COLORS[0], linestyle='--', linewidth=1.5, label=f'Avg (not readmitted): {readm_0.mean():.1f}d')
ax.axvline(readm_1.mean(), color=COLORS[1], linestyle='--', linewidth=1.5, label=f'Avg (readmitted): {readm_1.mean():.1f}d')
ax.legend(fontsize=9)
plt.tight_layout()
plt.savefig(OUT+'r3_length_of_stay.png', dpi=150)
plt.close()
print("✅ Chart 3 saved")

# ══════════════════════════════════════════════════════════
# FIGURE 4 — Risk Factors Heatmap
# ══════════════════════════════════════════════════════════
risk_pivot = df.groupby(['diagnosis','discharge_type'])['readmitted_30days'].mean().unstack() * 100

fig, ax = plt.subplots(figsize=(12, 6))
sns.heatmap(risk_pivot, annot=True, fmt='.0f', cmap='RdYlGn_r',
            linewidths=0.5, ax=ax, cbar_kws={'label': 'Readmission Rate (%)'})
ax.set_title('Readmission Risk Heatmap — Diagnosis vs Discharge Type',
             fontsize=14, fontweight='bold', pad=15)
ax.set_xlabel('Discharge Type', fontsize=12)
ax.set_ylabel('Diagnosis', fontsize=12)
plt.tight_layout()
plt.savefig(OUT+'r4_risk_heatmap.png', dpi=150)
plt.close()
print("✅ Chart 4 saved")

# ══════════════════════════════════════════════════════════
# FIGURE 5 — Feature Importance (Random Forest)
# ══════════════════════════════════════════════════════════
le = LabelEncoder()
df_ml = df.copy()
for col in ['gender','diagnosis','insurance','discharge_type','age_group']:
    df_ml[col] = le.fit_transform(df_ml[col].astype(str))

features = ['age','length_of_stay','num_procedures','num_medications',
            'num_prev_admissions','diagnosis','discharge_type','insurance']
X = df_ml[features]
y = df_ml['readmitted_30days']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

importance = pd.Series(model.feature_importances_, index=features).sort_values(ascending=True)
fig, ax = plt.subplots(figsize=(11, 5))
bars = ax.barh(importance.index, importance.values,
               color=COLORS[:len(importance)], edgecolor='white', height=0.55)
ax.bar_label(bars, fmt='%.3f', padding=4, fontsize=10, fontweight='bold')
ax.set_title('Feature Importance — What Drives 30-Day Readmission?',
             fontsize=14, fontweight='bold', pad=15)
ax.set_xlabel('Importance Score', fontsize=12)
plt.tight_layout()
plt.savefig(OUT+'r5_feature_importance.png', dpi=150)
plt.close()
print("✅ Chart 5 saved")

# Print model performance
acc = model.score(X_test, y_test)
print(f"\n📊 Model Accuracy: {acc*100:.1f}%")
print(f"   Top risk factor: {importance.idxmax()}")
print(f"   Overall readmission rate: {y.mean()*100:.1f}%")
print("\n🎉 All 5 charts generated!")
