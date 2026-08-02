import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, roc_auc_score, confusion_matrix,
                              classification_report, roc_curve)

sns.set_style('whitegrid')
df = pd.read_csv('/home/claude/project/customer_churn.csv')

# ---------- EDA ----------
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
sns.countplot(data=df, x='churn', ax=axes[0], palette=['#4C72B0', '#DD8452'])
axes[0].set_title('Churn Distribution')
axes[0].set_xticklabels(['No Churn', 'Churn'])

churn_by_contract = df.groupby('contract_type')['churn'].mean().sort_values()
churn_by_contract.plot(kind='barh', ax=axes[1], color='#55A868')
axes[1].set_title('Churn Rate by Contract Type')
axes[1].set_xlabel('Churn Rate')
plt.tight_layout()
plt.savefig('/home/claude/project/eda_overview.png', dpi=150)
plt.close()

# ---------- Preprocessing ----------
data = df.drop(columns=['customer_id']).copy()
cat_cols = ['contract_type', 'internet_service', 'tech_support',
            'online_security', 'payment_method']
encoders = {}
for c in cat_cols:
    le = LabelEncoder()
    data[c] = le.fit_transform(data[c])
    encoders[c] = le

X = data.drop(columns=['churn'])
y = data['churn']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

scaler = StandardScaler()
num_cols = ['tenure_months', 'monthly_charges', 'total_charges', 'num_support_calls']
X_train_scaled = X_train.copy()
X_test_scaled = X_test.copy()
X_train_scaled[num_cols] = scaler.fit_transform(X_train[num_cols])
X_test_scaled[num_cols] = scaler.transform(X_test[num_cols])

# ---------- Models ----------
results = {}

log_reg = LogisticRegression(max_iter=1000, random_state=42)
log_reg.fit(X_train_scaled, y_train)
pred_lr = log_reg.predict(X_test_scaled)
proba_lr = log_reg.predict_proba(X_test_scaled)[:, 1]

rf = RandomForestClassifier(n_estimators=200, max_depth=8, random_state=42)
rf.fit(X_train, y_train)
pred_rf = rf.predict(X_test)
proba_rf = rf.predict_proba(X_test)[:, 1]

for name, y_pred, y_proba in [('Logistic Regression', pred_lr, proba_lr),
                                ('Random Forest', pred_rf, proba_rf)]:
    results[name] = {
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred),
        'recall': recall_score(y_test, y_pred),
        'f1': f1_score(y_test, y_pred),
        'roc_auc': roc_auc_score(y_test, y_proba),
    }

results_df = pd.DataFrame(results).T.round(4)
print(results_df)
results_df.to_csv('/home/claude/project/model_results.csv')

# Pick best model = Random Forest (usually stronger on this data)
best_name = results_df['roc_auc'].idxmax()
print(f"\nBest model: {best_name}")

# ---------- Confusion matrix (best model) ----------
best_pred = pred_rf if best_name == 'Random Forest' else pred_lr
cm = confusion_matrix(y_test, best_pred)
plt.figure(figsize=(4.5, 4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['No Churn', 'Churn'], yticklabels=['No Churn', 'Churn'])
plt.title(f'Confusion Matrix — {best_name}')
plt.ylabel('Actual')
plt.xlabel('Predicted')
plt.tight_layout()
plt.savefig('/home/claude/project/confusion_matrix.png', dpi=150)
plt.close()

# ---------- ROC curve ----------
plt.figure(figsize=(5, 4.5))
for name, y_proba in [('Logistic Regression', proba_lr), ('Random Forest', proba_rf)]:
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    auc = results[name]['roc_auc']
    plt.plot(fpr, tpr, label=f'{name} (AUC={auc:.3f})')
plt.plot([0, 1], [0, 1], 'k--', alpha=0.4)
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve')
plt.legend()
plt.tight_layout()
plt.savefig('/home/claude/project/roc_curve.png', dpi=150)
plt.close()

# ---------- Feature importance (Random Forest) ----------
importances = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)
plt.figure(figsize=(6, 4.5))
importances.plot(kind='barh', color='#C44E52')
plt.gca().invert_yaxis()
plt.title('Feature Importance — Random Forest')
plt.tight_layout()
plt.savefig('/home/claude/project/feature_importance.png', dpi=150)
plt.close()

print("\nTop features:")
print(importances.head(6))

print("\nClassification report (best model):")
print(classification_report(y_test, best_pred))
