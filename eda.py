"""
Heart Disease EDA - Exploratory Data Analysis
=============================================
Generates plots and insights from the dataset.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# ── Style ──────────────────────────────────────────────────────────────────
plt.style.use('dark_background')
PALETTE = ['#e74c3c', '#3498db']
BG = '#0d1117'
CARD = '#161b22'
ACCENT = '#e74c3c'
BLUE   = '#3498db'
TEXT   = '#c9d1d9'

def set_ax(ax, title=''):
    ax.set_facecolor(CARD)
    ax.tick_params(colors=TEXT, labelsize=9)
    for spine in ax.spines.values():
        spine.set_color('#30363d')
    if title:
        ax.set_title(title, color=TEXT, fontsize=11, fontweight='bold', pad=10)
    ax.xaxis.label.set_color(TEXT)
    ax.yaxis.label.set_color(TEXT)

# ── Load ───────────────────────────────────────────────────────────────────
df = pd.read_csv('heart.csv')
print("=" * 55)
print("  HEART DISEASE DATASET - EDA REPORT")
print("=" * 55)
print(f"\n📊 Shape          : {df.shape}")
print(f"🔢 Features       : {df.shape[1] - 1}")
print(f"🎯 Target dist.   : {df['target'].value_counts().to_dict()}")
print(f"❓ Missing values  : {df.isnull().sum().sum()}")

print("\n── Descriptive Statistics ──")
print(df.describe().round(2).to_string())

# Rename for display
label_map = {
    'age': 'Age', 'sex': 'Sex', 'cp': 'Chest Pain', 'trestbps': 'Resting BP',
    'chol': 'Cholesterol', 'fbs': 'Fasting BS', 'restecg': 'Rest ECG',
    'thalach': 'Max HR', 'exang': 'Exercise Angina', 'oldpeak': 'ST Depression',
    'slope': 'Slope', 'ca': 'Vessels', 'thal': 'Thalassemia', 'target': 'Heart Disease'
}

# ═══════════════════════════════════════════════════════════════════════════
# FIGURE 1 – Distribution Overview
# ═══════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(4, 4, figsize=(18, 14))
fig.patch.set_facecolor(BG)
fig.suptitle('Feature Distributions', color='white', fontsize=16, fontweight='bold', y=1.01)

for i, col in enumerate(df.columns):
    ax = axes[i // 4][i % 4]
    if df[col].nunique() <= 5:
        counts = df.groupby([col, 'target']).size().unstack(fill_value=0)
        counts.plot(kind='bar', ax=ax, color=PALETTE, edgecolor='none', width=0.7)
        ax.legend(['No Disease', 'Disease'], fontsize=7, facecolor=CARD, labelcolor=TEXT)
    else:
        for t, c in zip([0, 1], PALETTE):
            df[df['target'] == t][col].plot(kind='hist', ax=ax, alpha=0.6,
                                            bins=20, color=c, edgecolor='none')
    set_ax(ax, label_map.get(col, col))
    ax.set_xlabel('')

# Hide last subplot (14 features + target = 14 plots, grid = 16)
axes[3][2].set_visible(False)
axes[3][3].set_visible(False)

plt.tight_layout()
plt.savefig('eda_distributions.png', dpi=150, bbox_inches='tight',
            facecolor=BG, edgecolor='none')
plt.close()
print("\n✅ Saved: eda_distributions.png")

# ═══════════════════════════════════════════════════════════════════════════
# FIGURE 2 – Correlation Heatmap + Key Insights
# ═══════════════════════════════════════════════════════════════════════════
fig = plt.figure(figsize=(18, 8))
fig.patch.set_facecolor(BG)
gs = gridspec.GridSpec(1, 2, figure=fig, wspace=0.35)

# Heatmap
ax1 = fig.add_subplot(gs[0])
corr = df.corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
cmap = sns.diverging_palette(10, 220, sep=10, as_cmap=True)
sns.heatmap(corr, mask=mask, cmap=cmap, center=0, vmin=-1, vmax=1,
            annot=True, fmt='.2f', annot_kws={'size': 7},
            linewidths=0.5, linecolor='#0d1117',
            cbar_kws={'shrink': 0.8}, ax=ax1)
ax1.set_facecolor(CARD)
ax1.set_title('Correlation Matrix', color='white', fontsize=13, fontweight='bold')
ax1.tick_params(colors=TEXT, labelsize=8)

# Top correlations with target
ax2 = fig.add_subplot(gs[1])
target_corr = corr['target'].drop('target').sort_values()
colors = [ACCENT if v < 0 else BLUE for v in target_corr]
bars = ax2.barh(target_corr.index, target_corr.values, color=colors, edgecolor='none', height=0.7)
ax2.axvline(0, color=TEXT, linewidth=0.8, linestyle='--', alpha=0.5)
for bar, val in zip(bars, target_corr.values):
    ax2.text(val + (0.01 if val >= 0 else -0.01), bar.get_y() + bar.get_height()/2,
             f'{val:.2f}', va='center', ha='left' if val >= 0 else 'right',
             color=TEXT, fontsize=8)
set_ax(ax2, 'Feature Correlation with Heart Disease')
ax2.set_xlabel('Correlation Coefficient')
ax2.set_yticklabels([label_map.get(l.get_text(), l.get_text()) for l in ax2.get_yticklabels()])

plt.savefig('eda_correlation.png', dpi=150, bbox_inches='tight',
            facecolor=BG, edgecolor='none')
plt.close()
print("✅ Saved: eda_correlation.png")

# ═══════════════════════════════════════════════════════════════════════════
# FIGURE 3 – Key Clinical Insights
# ═══════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(2, 3, figsize=(18, 10))
fig.patch.set_facecolor(BG)
fig.suptitle('Key Clinical Insights', color='white', fontsize=16, fontweight='bold')

# 1. Age distribution by target
ax = axes[0][0]
for t, c, lbl in zip([0,1], PALETTE, ['No Disease','Disease']):
    df[df['target']==t]['age'].plot(kind='hist', bins=20, ax=ax,
                                    alpha=0.7, color=c, label=lbl, edgecolor='none')
ax.legend(facecolor=CARD, labelcolor=TEXT, fontsize=9)
set_ax(ax, 'Age Distribution by Diagnosis')
ax.set_xlabel('Age')

# 2. Chest pain type
ax = axes[0][1]
cp_labels = ['Typical Angina', 'Atypical Angina', 'Non-anginal', 'Asymptomatic']
cp_counts = df.groupby(['cp', 'target']).size().unstack(fill_value=0)
cp_counts.index = cp_labels[:len(cp_counts)]
cp_counts.plot(kind='bar', ax=ax, color=PALETTE, edgecolor='none', width=0.7)
ax.set_xticklabels(cp_labels[:len(cp_counts)], rotation=20, ha='right')
ax.legend(['No Disease','Disease'], facecolor=CARD, labelcolor=TEXT, fontsize=9)
set_ax(ax, 'Chest Pain Type vs Disease')

# 3. Max HR vs Age scatter
ax = axes[0][2]
for t, c, lbl in zip([0,1], PALETTE, ['No Disease','Disease']):
    sub = df[df['target']==t]
    ax.scatter(sub['age'], sub['thalach'], c=c, alpha=0.5, s=25, label=lbl)
ax.legend(facecolor=CARD, labelcolor=TEXT, fontsize=9)
set_ax(ax, 'Age vs Max Heart Rate')
ax.set_xlabel('Age'); ax.set_ylabel('Max Heart Rate')

# 4. Cholesterol boxplot
ax = axes[1][0]
data_no  = df[df['target']==0]['chol']
data_yes = df[df['target']==1]['chol']
bp = ax.boxplot([data_no, data_yes], patch_artist=True,
                medianprops=dict(color='white', linewidth=2),
                whiskerprops=dict(color=TEXT), capprops=dict(color=TEXT),
                flierprops=dict(marker='o', markerfacecolor=TEXT, markersize=4))
for patch, color in zip(bp['boxes'], PALETTE):
    patch.set_facecolor(color); patch.set_alpha(0.7)
ax.set_xticklabels(['No Disease', 'Disease'])
set_ax(ax, 'Cholesterol Distribution')
ax.set_ylabel('Cholesterol (mg/dL)')

# 5. ST Depression
ax = axes[1][1]
for t, c, lbl in zip([0,1], PALETTE, ['No Disease','Disease']):
    df[df['target']==t]['oldpeak'].plot(kind='hist', bins=20, ax=ax,
                                        alpha=0.7, color=c, label=lbl, edgecolor='none')
ax.legend(facecolor=CARD, labelcolor=TEXT, fontsize=9)
set_ax(ax, 'ST Depression by Diagnosis')
ax.set_xlabel('ST Depression (oldpeak)')

# 6. Risk factor summary
ax = axes[1][2]
risk_factors = {
    'Asymptomatic CP': df[df['cp']==0]['target'].mean(),
    'Exercise Angina': df[df['exang']==1]['target'].mean(),
    'High BP (>140)': df[df['trestbps']>140]['target'].mean(),
    'High Chol (>240)': df[df['chol']>240]['target'].mean(),
    'Low Max HR (<140)': df[df['thalach']<140]['target'].mean(),
    'Age > 55': df[df['age']>55]['target'].mean(),
    'Male': df[df['sex']==1]['target'].mean(),
}
rf_df = pd.Series(risk_factors).sort_values()
colors_rf = [ACCENT if v > 0.5 else BLUE for v in rf_df.values]
bars = ax.barh(rf_df.index, rf_df.values, color=colors_rf, edgecolor='none', height=0.7)
ax.axvline(0.5, color='yellow', linewidth=1, linestyle='--', alpha=0.6)
for bar, val in zip(bars, rf_df.values):
    ax.text(val + 0.01, bar.get_y() + bar.get_height()/2,
            f'{val:.0%}', va='center', color=TEXT, fontsize=8)
set_ax(ax, 'Disease Rate by Risk Factor')
ax.set_xlabel('Proportion with Heart Disease')
ax.set_xlim(0, 1)

plt.tight_layout()
plt.savefig('eda_insights.png', dpi=150, bbox_inches='tight',
            facecolor=BG, edgecolor='none')
plt.close()
print("✅ Saved: eda_insights.png")
print("\n🎉 EDA complete! 3 figures generated.")
