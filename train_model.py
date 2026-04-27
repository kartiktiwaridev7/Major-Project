"""
Heart Disease ML Model Training
================================
Trains & evaluates multiple models, saves best one with scaler.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import joblib
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    roc_curve, auc, roc_auc_score
)

# ── Style ──────────────────────────────────────────────────────────────────
plt.style.use('dark_background')
BG = '#0d1117'; CARD = '#161b22'; ACCENT = '#e74c3c'; BLUE = '#3498db'; TEXT = '#c9d1d9'

def set_ax(ax, title=''):
    ax.set_facecolor(CARD)
    ax.tick_params(colors=TEXT, labelsize=9)
    for spine in ax.spines.values(): spine.set_color('#30363d')
    if title: ax.set_title(title, color=TEXT, fontsize=11, fontweight='bold', pad=10)
    ax.xaxis.label.set_color(TEXT); ax.yaxis.label.set_color(TEXT)

# ═══════════════════════════════════════════════════════════════════════════
# 1. Load & Prepare
# ═══════════════════════════════════════════════════════════════════════════
df = pd.read_csv('heart.csv')
X = df.drop('target', axis=1)
y = df['target']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"Train: {X_train.shape[0]} | Test: {X_test.shape[0]}")

# ═══════════════════════════════════════════════════════════════════════════
# 2. Train Multiple Models
# ═══════════════════════════════════════════════════════════════════════════
models = {
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
    'Random Forest':       RandomForestClassifier(n_estimators=200, max_depth=6, random_state=42),
    'Gradient Boosting':   GradientBoostingClassifier(n_estimators=200, max_depth=4, random_state=42),
    'SVM':                 SVC(probability=True, kernel='rbf', C=1.0, random_state=42),
    'KNN':                 KNeighborsClassifier(n_neighbors=7),
}

scaler   = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s  = scaler.transform(X_test)

results = {}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

print("\n── Model Evaluation ──────────────────────────────────")
for name, model in models.items():
    model.fit(X_train_s, y_train)
    y_pred  = model.predict(X_test_s)
    y_proba = model.predict_proba(X_test_s)[:, 1]
    cv_scores = cross_val_score(model, X_train_s, y_train, cv=cv, scoring='accuracy')
    results[name] = {
        'model':    model,
        'accuracy': accuracy_score(y_test, y_pred),
        'roc_auc':  roc_auc_score(y_test, y_proba),
        'cv_mean':  cv_scores.mean(),
        'cv_std':   cv_scores.std(),
        'y_pred':   y_pred,
        'y_proba':  y_proba,
    }
    print(f"  {name:<22} Acc={results[name]['accuracy']:.4f}  "
          f"AUC={results[name]['roc_auc']:.4f}  "
          f"CV={cv_scores.mean():.4f}±{cv_scores.std():.4f}")

# Best model
best_name = max(results, key=lambda k: results[k]['roc_auc'])
best      = results[best_name]
print(f"\n🏆 Best Model: {best_name}  (AUC={best['roc_auc']:.4f})")
print(f"\n── Classification Report ({best_name}) ──")
print(classification_report(y_test, best['y_pred'], target_names=['No Disease','Disease']))

# ═══════════════════════════════════════════════════════════════════════════
# 3. Save Model
# ═══════════════════════════════════════════════════════════════════════════
joblib.dump({'model': best['model'], 'scaler': scaler, 'features': list(X.columns)},
            'heart_model.pkl')
print("💾 Saved: heart_model.pkl")

# ═══════════════════════════════════════════════════════════════════════════
# 4. Evaluation Plots
# ═══════════════════════════════════════════════════════════════════════════
fig = plt.figure(figsize=(20, 14))
fig.patch.set_facecolor(BG)
gs = gridspec.GridSpec(2, 3, figure=fig, wspace=0.35, hspace=0.4)

# ── 4a. Model Comparison ─────────────────────────────────────────────────
ax = fig.add_subplot(gs[0, 0])
names = list(results.keys())
accs  = [results[n]['accuracy'] for n in names]
aucs  = [results[n]['roc_auc']  for n in names]
x = np.arange(len(names)); w = 0.35
ax.bar(x - w/2, accs, w, color=BLUE,  alpha=0.8, label='Accuracy',  edgecolor='none')
ax.bar(x + w/2, aucs, w, color=ACCENT, alpha=0.8, label='ROC-AUC',  edgecolor='none')
ax.set_xticks(x); ax.set_xticklabels([n.replace(' ','\n') for n in names], fontsize=8)
ax.set_ylim(0.5, 1.05); ax.legend(facecolor=CARD, labelcolor=TEXT, fontsize=9)
set_ax(ax, 'Model Comparison')

# ── 4b. ROC Curves ─────────────────────────────────────────────────────
ax = fig.add_subplot(gs[0, 1])
colors_roc = ['#e74c3c','#3498db','#2ecc71','#f39c12','#9b59b6']
for (name, res), col in zip(results.items(), colors_roc):
    fpr, tpr, _ = roc_curve(y_test, res['y_proba'])
    ax.plot(fpr, tpr, color=col, lw=2, label=f"{name} ({res['roc_auc']:.3f})")
ax.plot([0,1],[0,1], 'w--', lw=1, alpha=0.4)
ax.legend(fontsize=7, facecolor=CARD, labelcolor=TEXT, loc='lower right')
set_ax(ax, 'ROC Curves')
ax.set_xlabel('False Positive Rate'); ax.set_ylabel('True Positive Rate')

# ── 4c. Confusion Matrix (best model) ───────────────────────────────────
ax = fig.add_subplot(gs[0, 2])
cm = confusion_matrix(y_test, best['y_pred'])
im = ax.imshow(cm, cmap='Reds', aspect='auto')
ax.set_xticks([0,1]); ax.set_yticks([0,1])
ax.set_xticklabels(['No Disease','Disease'], color=TEXT, fontsize=9)
ax.set_yticklabels(['No Disease','Disease'], color=TEXT, fontsize=9)
for i in range(2):
    for j in range(2):
        ax.text(j, i, str(cm[i,j]), ha='center', va='center',
                color='white', fontsize=18, fontweight='bold')
ax.set_xlabel('Predicted'); ax.set_ylabel('Actual')
set_ax(ax, f'Confusion Matrix – {best_name}')

# ── 4d. Feature Importance ───────────────────────────────────────────────
ax = fig.add_subplot(gs[1, 0])
feat_names = list(X.columns)
feat_labels = {
    'age':'Age','sex':'Sex','cp':'Chest Pain','trestbps':'Resting BP',
    'chol':'Cholesterol','fbs':'Fasting BS','restecg':'Rest ECG',
    'thalach':'Max HR','exang':'Exercise Angina','oldpeak':'ST Dep',
    'slope':'Slope','ca':'Vessels','thal':'Thalassemia'
}
if hasattr(best['model'], 'feature_importances_'):
    importances = best['model'].feature_importances_
    idx = np.argsort(importances)
    ax.barh([feat_labels.get(feat_names[i], feat_names[i]) for i in idx],
            importances[idx], color=BLUE, alpha=0.8, edgecolor='none')
elif hasattr(best['model'], 'coef_'):
    importances = np.abs(best['model'].coef_[0])
    idx = np.argsort(importances)
    ax.barh([feat_labels.get(feat_names[i], feat_names[i]) for i in idx],
            importances[idx], color=BLUE, alpha=0.8, edgecolor='none')
set_ax(ax, f'Feature Importance – {best_name}')
ax.set_xlabel('Importance')

# ── 4e. CV Score Distributions ──────────────────────────────────────────
ax = fig.add_subplot(gs[1, 1])
cv_means = [results[n]['cv_mean'] for n in names]
cv_stds  = [results[n]['cv_std']  for n in names]
x2 = np.arange(len(names))
bars = ax.bar(x2, cv_means, color=[ACCENT if n==best_name else BLUE for n in names],
              alpha=0.8, edgecolor='none')
ax.errorbar(x2, cv_means, yerr=cv_stds, fmt='none', color='white', capsize=5, linewidth=2)
ax.set_xticks(x2); ax.set_xticklabels([n.replace(' ','\n') for n in names], fontsize=8)
ax.set_ylim(0.5, 1.05)
set_ax(ax, '5-Fold CV Accuracy')

# ── 4f. Predicted Probability Distribution ──────────────────────────────
ax = fig.add_subplot(gs[1, 2])
for t, c, lbl in zip([0,1], ['#3498db','#e74c3c'], ['No Disease','Disease']):
    mask = (y_test.values == t)
    ax.hist(best['y_proba'][mask], bins=20, alpha=0.7, color=c, label=lbl, edgecolor='none')
ax.axvline(0.5, color='white', linestyle='--', linewidth=1.5, label='Decision Boundary')
ax.legend(facecolor=CARD, labelcolor=TEXT, fontsize=9)
set_ax(ax, 'Predicted Probability Distribution')
ax.set_xlabel('P(Heart Disease)'); ax.set_ylabel('Count')

plt.suptitle(f'Heart Disease Model Evaluation  ·  Best: {best_name}',
             color='white', fontsize=15, fontweight='bold', y=1.01)
plt.savefig('model_evaluation.png', dpi=150, bbox_inches='tight',
            facecolor=BG, edgecolor='none')
plt.close()
print("✅ Saved: model_evaluation.png")
print("\n🎉 Model training complete!")
