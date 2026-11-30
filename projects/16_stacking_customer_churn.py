# ---- Step 1 — Tools ----
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split, cross_val_score, cross_val_predict, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, StackingClassifier, VotingClassifier
from sklearn.metrics import roc_auc_score

# ---- Step 2 — 3\,000 telecom customers: who will cancel (churn)? ----
X, y = make_classification(n_samples=3000, n_features=15, n_informative=7,
    n_redundant=3, n_clusters_per_class=3, flip_y=0.05, class_sep=0.9,
    random_state=8)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=0)
cv = StratifiedKFold(5, shuffle=True, random_state=0)

# ---- Step 3 — Four very different base models ----
base = [("logreg", make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))),
        ("knn", make_pipeline(StandardScaler(), KNeighborsClassifier(15))),
        ("svm", make_pipeline(StandardScaler(), SVC(C=3, probability=True, random_state=0))),
        ("forest", RandomForestClassifier(300, n_jobs=-1, random_state=0))]
for name, m in base:
    s = cross_val_score(m, X_tr, y_tr, cv=cv, scoring="roc_auc")
    print(f"{name:<7} CV AUC = {s.mean():.4f}")

# ---- Step 4 — Look under the hood: out-of-fold predictions ----
oof = pd.DataFrame({name: cross_val_predict(m, X_tr, y_tr, cv=cv,
                    method="predict_proba")[:, 1] for name, m in base})
print(oof.head().round(3))
print("Correlation between models:")
print(oof.corr().round(2))
meta = LogisticRegression().fit(oof, y_tr)
print("Meta-model weights:", {k: round(float(v), 2) for k, v in zip(oof.columns, meta.coef_[0])})

# ---- Step 5 — The real thing: StackingClassifier and a simple vote ----
stack = StackingClassifier(estimators=base,
    final_estimator=LogisticRegression(),
    cv=cv, stack_method="predict_proba", n_jobs=-1)
vote = VotingClassifier(estimators=base, voting="soft", n_jobs=-1)
results = {}
for name, m in base + [("voting", vote), ("STACKING", stack)]:
    m.fit(X_tr, y_tr)
    results[name] = roc_auc_score(y_te, m.predict_proba(X_te)[:, 1])
for name, auc in results.items():
    print(f"{name:<8} test AUC = {auc:.4f}")

# ---- Step 6 — Picture the league table ----
names = list(results)
plt.barh(names, [results[k] for k in names])
plt.xlim(min(results.values()) - 0.02, 1.0)
plt.xlabel("test ROC-AUC"); plt.title("Base models vs voting vs stacking")
plt.show()
