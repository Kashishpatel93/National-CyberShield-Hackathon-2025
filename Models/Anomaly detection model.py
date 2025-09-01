"""
Money Laundering Detection with One-Class SVM
---------------------------------------------
- Trains on mostly normal transactions.
- Flags anomalies as potential laundering.
"""

import pandas as pd
import numpy as np
from sklearn.svm import OneClassSVM
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, roc_auc_score, average_precision_score
import matplotlib.pyplot as plt

# === Load dataset (replace with your CSV path) ===
df = pd.read_csv("transactions.csv")

# Example features (adjust for your schema)
features = ["amount", "hours_since_last", "country_risk"]
X = df[features].fillna(0.0).values
y = df["is_suspicious"].values if "is_suspicious" in df.columns else None

# === Train One-Class SVM ===
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

ocsvm = OneClassSVM(nu=0.05, kernel="rbf", gamma="scale")
ocsvm.fit(X_scaled)

# === Predict anomalies ===
scores = -ocsvm.decision_function(X_scaled)     # anomaly score (higher = more suspicious)
preds = ocsvm.predict(X_scaled)
preds = np.where(preds == -1, 1, 0)  # -1=anomaly -> suspicious(1)

# === Evaluate if labels available ===
if y is not None:
    print(classification_report(y, preds, digits=3))
    print("ROC-AUC:", roc_auc_score(y, scores))
    print("PR-AUC:", average_precision_score(y, scores))

# === Save results ===
df["anomaly_score"] = scores
df["predicted_suspicious"] = preds
df.to_csv("ocsvm_results.csv", index=False)
print("Results saved to ocsvm_results.csv")

# === Plot anomalies ===
plt.figure(figsize=(10,4))
plt.plot(scores, label="Anomaly Score")
plt.scatter(np.where(preds==1), scores[preds==1], color="red", label="Predicted suspicious")
if y is not None:
    plt.scatter(np.where(y==1), scores[y==1], marker="x", color="black", label="True suspicious")
plt.legend()
plt.title("Money Laundering Anomaly Detection (One-Class SVM)")
plt.show()
