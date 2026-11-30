# ---- Step 1 — Tools ----
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import roc_auc_score, average_precision_score, confusion_matrix

# ---- Step 2 — 20\,000 credit-card customers; only about 10\% default ----
rng = np.random.default_rng(42)
n = 20000
df = pd.DataFrame({
    "limit": rng.lognormal(8.5, 0.6, n).round(-2),
    "age": rng.integers(21, 70, n),
    "utilisation": rng.beta(2, 3, n).round(3),
    "late_payments": rng.poisson(0.6, n),
    "income": rng.lognormal(10.6, 0.5, n).round(-2),
    "tenure_years": rng.integers(0, 20, n)})
df.loc[rng.random(n) < 0.05, "income"] = np.nan
z = (-5.0 + 4.5*df.utilisation + 1.3*df.late_payments - 0.9*np.log(df.limit/5000)
     - 0.06*(df.age - 40).clip(upper=0) - 0.08*df.tenure_years
     + 1.5*(df.utilisation > 0.7)*(df.late_payments > 1))
df["default"] = (rng.random(n) < 1/(1 + np.exp(-z))).astype(int)
print("Default rate:", df["default"].mean().round(3))
X, y = df.drop(columns="default"), df["default"]
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=0)
X_fit, X_val, y_fit, y_val = train_test_split(X_tr, y_tr, test_size=0.2, stratify=y_tr, random_state=0)

# ---- Step 3 — Train XGBoost with early stopping ----
ratio = (y_fit == 0).sum() / (y_fit == 1).sum()
model = xgb.XGBClassifier(
    n_estimators=2000, learning_rate=0.03,
    max_depth=4, min_child_weight=5,
    subsample=0.8, colsample_bytree=0.8,
    reg_lambda=1.0, gamma=0.1,
    scale_pos_weight=ratio,
    eval_metric="auc", early_stopping_rounds=100,
    tree_method="hist", random_state=0)
t0 = time.time()
model.fit(X_fit, y_fit, eval_set=[(X_val, y_val)], verbose=False)
print(f"XGBoost trained in {time.time()-t0:.1f}s; best iteration = {model.best_iteration}")

# ---- Step 4 — Evaluate on the locked test set ----
p = model.predict_proba(X_te)[:, 1]
print("Test ROC-AUC:", round(roc_auc_score(y_te, p), 3))
print("Test PR-AUC :", round(average_precision_score(y_te, p), 3), "(baseline =", round(y_te.mean(), 3), ")")
for t in [0.5, 0.7]:
    tn, fp, fn, tp = confusion_matrix(y_te, p >= t).ravel()
    print(f"threshold {t}: caught {tp}/{tp+fn} defaulters, {fp} false alarms")

# ---- Step 5 — Compare with classic gradient boosting ----
t0 = time.time()
gbc = GradientBoostingClassifier(n_estimators=300, max_depth=4, learning_rate=0.05,
                                 random_state=0).fit(X_tr.fillna(X_tr.income.median()), y_tr)
print(f"sklearn GB: {time.time()-t0:.1f}s, test AUC = "
      f"{roc_auc_score(y_te, gbc.predict_proba(X_te.fillna(X_tr.income.median()))[:, 1]):.3f}")

# ---- Step 6 — What drives default risk? ----
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
res = model.evals_result()["validation_0"]["auc"]
ax[0].plot(res); ax[0].axvline(model.best_iteration, ls="--", c="gray")
ax[0].set(title="Validation AUC while training", xlabel="trees", ylabel="AUC")
gain = pd.Series(model.get_booster().get_score(importance_type="gain"))
gain.sort_values().plot.barh(ax=ax[1])
ax[1].set(title="Feature importance (gain)", xlabel="average gain")
plt.show()
