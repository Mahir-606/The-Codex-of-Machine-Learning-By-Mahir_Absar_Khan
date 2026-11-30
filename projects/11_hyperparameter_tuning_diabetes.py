# ---- Step 1 — Tools ----
import time
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import randint
from sklearn.datasets import load_diabetes
from sklearn.model_selection import (train_test_split, KFold, cross_val_score,
    GridSearchCV, RandomizedSearchCV, validation_curve)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor

# ---- Step 2 — Data and a locked test set ----
X, y = load_diabetes(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
cv = KFold(n_splits=5, shuffle=True, random_state=0)

# ---- Step 3 — Baselines with default settings ----
knn = make_pipeline(StandardScaler(), KNeighborsRegressor())
tree = DecisionTreeRegressor(random_state=0)
for name, m in [("kNN default", knn), ("tree default", tree)]:
    s = cross_val_score(m, X_tr, y_tr, cv=cv, scoring="r2")
    print(f"{name:<13} CV R2 = {s.mean():.3f} +/- {s.std():.3f}")

# ---- Step 4 — Grid search for k-NN ----
grid = {"kneighborsregressor__n_neighbors": list(range(3, 41, 2)),
        "kneighborsregressor__weights": ["uniform", "distance"],
        "kneighborsregressor__p": [1, 2]}
t0 = time.time()
gs = GridSearchCV(knn, grid, cv=cv, scoring="r2", n_jobs=-1).fit(X_tr, y_tr)
print(f"Grid search: {len(gs.cv_results_['params'])} combos in {time.time()-t0:.1f}s")
print("  best:", gs.best_params_, "CV R2 =", round(gs.best_score_, 3))

# ---- Step 5 — Random search for the tree ----
dist = {"max_depth": randint(2, 12),
        "min_samples_leaf": randint(1, 60),
        "max_features": [None, "sqrt", 0.5]}
t0 = time.time()
rs = RandomizedSearchCV(tree, dist, n_iter=40, cv=cv, scoring="r2",
                        random_state=0, n_jobs=-1).fit(X_tr, y_tr)
print(f"Random search: 40 combos in {time.time()-t0:.1f}s")
print("  best:", rs.best_params_, "CV R2 =", round(rs.best_score_, 3))

# ---- Step 6 — Validation curve: see under- and overfitting ----
depths = np.arange(1, 13)
tr_s, va_s = validation_curve(DecisionTreeRegressor(min_samples_leaf=20, random_state=0),
    X_tr, y_tr, param_name="max_depth", param_range=depths, cv=cv, scoring="r2")
plt.plot(depths, tr_s.mean(1), "o-", label="training")
plt.plot(depths, va_s.mean(1), "s-", label="validation")
plt.xlabel("max_depth"); plt.ylabel("R2"); plt.legend()
plt.title("Validation curve for a regression tree")
plt.show()

# ---- Step 7 — The final exam (only now do we touch the test set) ----
for name, m in [("kNN tuned", gs.best_estimator_), ("tree tuned", rs.best_estimator_),
                ("tree default", tree.fit(X_tr, y_tr))]:
    print(f"{name:<13} test R2 = {m.score(X_te, y_te):.3f}")
