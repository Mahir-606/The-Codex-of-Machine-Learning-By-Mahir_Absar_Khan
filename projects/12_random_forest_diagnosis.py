# ---- Step 1 — Tools ----
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

# ---- Step 2 — Data ----
data = load_breast_cancer()
X = pd.DataFrame(data.data, columns=data.feature_names)
y = data.target
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, stratify=y, random_state=3)

# ---- Step 3 — One tree versus a forest ----
tree = DecisionTreeClassifier(random_state=0).fit(X_tr, y_tr)
forest = RandomForestClassifier(n_estimators=300,
    max_features="sqrt", oob_score=True,
    n_jobs=-1, random_state=0).fit(X_tr, y_tr)
print("Single tree   test accuracy:", round(tree.score(X_te, y_te), 3))
print("Random forest test accuracy:", round(forest.score(X_te, y_te), 3))
print("Forest OOB accuracy (free estimate):", round(forest.oob_score_, 3))

# ---- Step 4 — How many trees are enough? ----
sizes = [10, 25, 50, 100, 200, 300]
oob = []
for n in sizes:
    rf = RandomForestClassifier(n_estimators=n, oob_score=True,
                                random_state=0, n_jobs=-1).fit(X_tr, y_tr)
    oob.append(round(rf.oob_score_, 3))
print("OOB by forest size:", oob)

# ---- Step 5 — Which measurements does the forest rely on? ----
imp = pd.Series(forest.feature_importances_, index=X.columns)
top = imp.sort_values(ascending=False).head(10)
print(top.round(3))
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(sizes, oob, "o-"); ax[0].set_xscale("log")
ax[0].set(title="More trees, steadier accuracy", xlabel="number of trees", ylabel="OOB accuracy")
ax[1].barh(top.index[::-1], top.values[::-1])
ax[1].set(title="Top 10 features", xlabel="importance")
plt.show()

# ---- Step 6 — The forest votes on one patient ----
i = int(np.argmin(abs(forest.predict_proba(X_te)[:, 1] - 0.5)))
patient = X_te.iloc[[i]]
votes = np.array([t.predict(patient.values)[0] for t in forest.estimators_])
print(f"Trees voting benign: {int(votes.sum())} of 300")
print("Forest probability:", forest.predict_proba(patient)[0].round(3))
print("True label:", data.target_names[y_te[i]])
