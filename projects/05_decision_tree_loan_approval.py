# ---- Step 1 — Tools ----
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree, export_text

# ---- Step 2 — Create 600 loan applications ----
rng = np.random.default_rng(0)
n = 600
df = pd.DataFrame({
    "income": rng.normal(55, 18, n).clip(15, 150).round(),
    "credit_score": rng.normal(650, 70, n).clip(350, 850).round(),
    "debt_ratio": rng.uniform(0, 0.8, n).round(2),
    "years_employed": rng.integers(0, 25, n)})
good = ((df.credit_score > 620) & (df.debt_ratio < 0.45)) | (df.income > 95)
flip = rng.random(n) < 0.08
df["approved"] = np.where(flip, ~good, good).astype(int)
print(df.head())
print("Approval rate:", df.approved.mean().round(2))

# ---- Step 3 — Split ----
X = df.drop(columns="approved")
y = df["approved"]
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=0)

# ---- Step 4 — An unlimited tree versus a pruned tree ----
deep = DecisionTreeClassifier(random_state=0).fit(X_tr, y_tr)
small = DecisionTreeClassifier(max_depth=3, random_state=0).fit(X_tr, y_tr)
for name, t in [("unlimited", deep), ("depth 3", small)]:
    print(f"{name:>9}: leaves={t.get_n_leaves():3d}  "
          f"train={t.score(X_tr, y_tr):.3f}  test={t.score(X_te, y_te):.3f}")

# ---- Step 5 — Read the rules like a flowchart ----
print(export_text(small, feature_names=list(X.columns)))

# ---- Step 6 — Which features matter? ----
imp = pd.Series(small.feature_importances_, index=X.columns)
print(imp.sort_values(ascending=False).round(3))

# ---- Step 7 — Decide on a new applicant ----
new = pd.DataFrame([{"income": 48, "credit_score": 700,
                     "debt_ratio": 0.30, "years_employed": 4}])
print("Decision:", "APPROVE" if small.predict(new)[0] else "REJECT")
print("P(approve):", small.predict_proba(new)[0, 1].round(2))

# ---- Step 8 — Draw the tree ----
plt.figure(figsize=(13, 6))
plot_tree(small, feature_names=X.columns,
          class_names=["reject", "approve"], filled=True,
          rounded=True, fontsize=8, impurity=True)
plt.show()
