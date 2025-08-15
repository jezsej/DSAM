import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score, precision_score, recall_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from pathlib import Path
import os

# --- Load Data ---

DATA_DIR = Path(os.path.abspath("dataset/abide/processed"))

fnc = np.load(f"{DATA_DIR}/fncdata.npy")              # [N, R, R]
labels = np.load(f"{DATA_DIR}/labels.npy")            # [N,]
subjects = np.load(f"{DATA_DIR}/subjectIds.npy")      # [N,]
sites = np.load(f"{DATA_DIR}/site.npy")               # [N,] optional

print(f"Loaded {len(labels)} samples with shape {fnc.shape[1:]}")

# --- Extract upper triangle only (no diagonal) ---
def flatten_upper(mat):
    iu = np.triu_indices_from(mat, k=1)
    return mat[iu]

X = np.array([flatten_upper(f) for f in fnc])  # [N, D]
y = labels

# --- Standardize Features ---
X = StandardScaler().fit_transform(X)

# --- Cross-Validation ---
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

results = {
    "acc": [], "auc": [], "f1": [], "precision": [], "recall": []
}

print("\nRunning 5-fold cross-validation:")
for fold, (train_idx, test_idx) in enumerate(skf.split(X, y)):
    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]

    clf = LogisticRegression(max_iter=1000)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    y_prob = clf.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_prob)
    f1 = f1_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)

    print(f"[Fold {fold+1}] acc={acc:.3f} | auc={auc:.3f} | f1={f1:.3f}")

    results["acc"].append(acc)
    results["auc"].append(auc)
    results["f1"].append(f1)
    results["precision"].append(precision)
    results["recall"].append(recall)

# --- Aggregate Results ---
print("\n--- Mean Performance ---")
for k in results:
    mean = np.mean(results[k])
    std = np.std(results[k])
    print(f"{k.upper():<10}: {mean:.3f} ± {std:.3f}")