import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    roc_curve
)

# -----------------------------
# Load Dataset
# -----------------------------
sns.set_style("whitegrid")

df = pd.read_csv("customer_churn.csv")

print(df.head())
print(df.info())

# -----------------------------
# EDA
# -----------------------------
fig, axes = plt.subplots(1, 2, figsize=(11,4))

sns.countplot(
    data=df,
    x="churn",
    ax=axes[0],
    hue="churn",
    palette=["#4C72B0","#DD8452"],
    legend=False
)

axes[0].set_title("Churn Distribution")
axes[0].set_xticks([0,1])
axes[0].set_xticklabels(["No Churn","Churn"])

churn_by_contract = (
    df.groupby("contract_type")["churn"]
      .mean()
      .sort_values()
)

churn_by_contract.plot(
    kind="barh",
    ax=axes[1],
    color="#55A868"
)

axes[1].set_title("Churn Rate by Contract Type")
axes[1].set_xlabel("Churn Rate")

plt.tight_layout()
plt.savefig("eda_overview.png", dpi=150)
plt.close()

# -----------------------------
# Preprocessing
# -----------------------------
data = df.drop(columns=["customer_id"]).copy()

categorical_cols = [
    "contract_type",
    "internet_service",
    "tech_support",
    "online_security",
    "payment_method"
]

encoders = {}

for col in categorical_cols:
    encoder = LabelEncoder()
    data[col] = encoder.fit_transform(data[col])
    encoders[col] = encoder

X = data.drop(columns=["churn"])
y = data["churn"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

numeric_cols = [
    "tenure_months",
    "monthly_charges",
    "total_charges",
    "num_support_calls"
]

scaler = StandardScaler()

X_train_scaled = X_train.copy()
X_test_scaled = X_test.copy()

X_train_scaled[numeric_cols] = scaler.fit_transform(
    X_train[numeric_cols]
)

X_test_scaled[numeric_cols] = scaler.transform(
    X_test[numeric_cols]
)

# -----------------------------
# Logistic Regression
# -----------------------------
lr = LogisticRegression(
    max_iter=1000,
    random_state=42
)

lr.fit(X_train_scaled, y_train)

pred_lr = lr.predict(X_test_scaled)
proba_lr = lr.predict_proba(X_test_scaled)[:,1]

# -----------------------------
# Random Forest
# -----------------------------
rf = RandomForestClassifier(
    n_estimators=200,
    max_depth=8,
    random_state=42
)

rf.fit(X_train, y_train)

pred_rf = rf.predict(X_test)
proba_rf = rf.predict_proba(X_test)[:,1]

# -----------------------------
# Evaluation
# -----------------------------
results = {}

models = [
    ("Logistic Regression", pred_lr, proba_lr),
    ("Random Forest", pred_rf, proba_rf)
]

for name, pred, prob in models:

    results[name] = {
        "Accuracy": accuracy_score(y_test,pred),
        "Precision": precision_score(y_test,pred),
        "Recall": recall_score(y_test,pred),
        "F1 Score": f1_score(y_test,pred),
        "ROC AUC": roc_auc_score(y_test,prob)
    }

results_df = pd.DataFrame(results).T.round(4)

print("\nModel Performance")
print(results_df)

results_df.to_csv("model_results.csv")

best_model = results_df["ROC AUC"].idxmax()

print("\nBest Model:", best_model)

# -----------------------------
# Confusion Matrix
# -----------------------------
best_pred = pred_rf if best_model=="Random Forest" else pred_lr

cm = confusion_matrix(y_test,best_pred)

plt.figure(figsize=(5,4))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["No Churn","Churn"],
    yticklabels=["No Churn","Churn"]
)

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title(f"Confusion Matrix ({best_model})")

plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=150)
plt.close()

# -----------------------------
# ROC Curve
# -----------------------------
plt.figure(figsize=(6,5))

for name, prob in [
    ("Logistic Regression", proba_lr),
    ("Random Forest", proba_rf)
]:

    fpr, tpr, _ = roc_curve(y_test, prob)

    plt.plot(
        fpr,
        tpr,
        label=f"{name} (AUC={results[name]['ROC AUC']:.3f})"
    )

plt.plot([0,1],[0,1],"k--")

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()

plt.tight_layout()
plt.savefig("roc_curve.png", dpi=150)
plt.close()

# -----------------------------
# Feature Importance
# -----------------------------
importance = pd.Series(
    rf.feature_importances_,
    index=X.columns
).sort_values(ascending=False)

plt.figure(figsize=(7,5))

importance.plot(
    kind="barh",
    color="#C44E52"
)

plt.gca().invert_yaxis()

plt.title("Feature Importance")

plt.tight_layout()

plt.savefig("feature_importance.png", dpi=150)

plt.close()

print("\nTop Features")
print(importance.head(10))

# -----------------------------
# Classification Report
# -----------------------------
print("\nClassification Report\n")

print(classification_report(
    y_test,
    best_pred
))
