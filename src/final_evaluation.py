# src/final_evaluation.py
import joblib
import pandas as pd
import numpy as np
from sklearn.metrics import (
    confusion_matrix, classification_report,
    precision_score, recall_score, f1_score,
    roc_auc_score, precision_recall_curve, auc, roc_curve
)
import matplotlib.pyplot as plt

# --- Load test data ---
test_df = pd.read_csv("../data/processed/test_data.csv")
X_test = test_df.drop("Class", axis=1)
y_test = test_df["Class"]

# --- Load tuned models ---
rf = joblib.load("../models/tuned_random_forest.pkl")
xgb = joblib.load("../models/tuned_xgboost.pkl")
svm = joblib.load("../models/tuned_svm.pkl")

models = {"RandomForest": rf, "XGBoost": xgb, "SVM": svm}

results = []

for name, model in models.items():
    # predictions
    y_pred = model.predict(X_test)

    # probability / decision score
    if hasattr(model, "predict_proba"):
        y_score = model.predict_proba(X_test)[:, 1]
    elif hasattr(model, "decision_function"):
        y_score = model.decision_function(X_test)
    else:
        y_score = y_pred

    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    try:
        roc = roc_auc_score(y_test, y_score)
    except Exception:
        roc = np.nan

    # Confusion matrix and business cost
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
    cost_fn = 100
    cost_fp = 1
    expected_loss = fn * cost_fn + fp * cost_fp

    results.append({
        "Model": name,
        "Precision": prec,
        "Recall": rec,
        "F1": f1,
        "ROC-AUC": roc,
        "TP": int(tp),
        "FP": int(fp),
        "TN": int(tn),
        "FN": int(fn),
        "ExpectedLoss": expected_loss
    })

results_df = pd.DataFrame(results).sort_values("Recall", ascending=False)
print(results_df.to_markdown(index=False))

# --- Plot ROC and Precision-Recall Curves ---

plt.figure(figsize=(10, 4))

# ROC Curves
plt.subplot(1, 2, 1)
for name, model in models.items():
    if hasattr(model, "predict_proba") or hasattr(model, "decision_function"):
        if hasattr(model, "predict_proba"):
            s = model.predict_proba(X_test)[:, 1]
        else:
            s = model.decision_function(X_test)

        fpr, tpr, _ = roc_curve(y_test, s)
        plt.plot(fpr, tpr, label=f"{name} (AUC={roc_auc_score(y_test, s):.3f})")

plt.plot([0, 1], [0, 1], "--", color="gray")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curves")
plt.legend()

# Precision-Recall Curves
plt.subplot(1, 2, 2)
for name, model in models.items():
    if hasattr(model, "predict_proba") or hasattr(model, "decision_function"):
        if hasattr(model, "predict_proba"):
            s = model.predict_proba(X_test)[:, 1]
        else:
            s = model.decision_function(X_test)

        p, r, _ = precision_recall_curve(y_test, s)
        pr_auc = auc(r, p)
        plt.plot(r, p, label=f"{name} (AUC={pr_auc:.3f})")

plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall Curves")
plt.legend()

plt.tight_layout()
plt.show()
