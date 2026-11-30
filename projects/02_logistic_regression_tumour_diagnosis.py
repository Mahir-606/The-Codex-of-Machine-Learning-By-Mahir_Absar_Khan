# ---- Step 1 — Tools ----
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer, load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix,
    classification_report, roc_auc_score, RocCurveDisplay,
    ConfusionMatrixDisplay)

# ---- Step 2 — Load and look at the data ----
data = load_breast_cancer()
X, y = data.data, data.target
print("Shape of X:", X.shape)
print("Classes:", data.target_names)
print("Count per class:", np.bincount(y))

# ---- Step 3 — Split and scale ----
X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=0)
scaler = StandardScaler().fit(X_tr)
X_tr_s = scaler.transform(X_tr)
X_te_s = scaler.transform(X_te)

# ---- Step 4 — Train the model ----
model = LogisticRegression(max_iter=1000)
model.fit(X_tr_s, y_tr)

# ---- Step 5 — Peek inside: the sigmoid by hand ----
x0 = X_te_s[0]
z = np.dot(model.coef_[0], x0) + model.intercept_[0]
p = 1 / (1 + np.exp(-z))
print(f"z = {z:.2f}  ->  P(benign) by hand = {p:.4f}")
print(f"P(benign) from sklearn = {model.predict_proba([x0])[0,1]:.4f}")

# ---- Step 6 — Grade it on the test set ----
y_pred = model.predict(X_te_s)
proba = model.predict_proba(X_te_s)[:, 1]
print("Accuracy:", round(accuracy_score(y_te, y_pred), 3))
print("ROC-AUC :", round(roc_auc_score(y_te, proba), 3))
print(confusion_matrix(y_te, y_pred))
print(classification_report(y_te, y_pred,
      target_names=data.target_names, digits=3))

# ---- Step 7 — Moving the threshold ----
for t in [0.5, 0.9]:
    pred_t = (proba >= t).astype(int)
    cm = confusion_matrix(y_te, pred_t)
    print(f"threshold {t}: malignant missed = {cm[0,1]}")

# ---- Step 8 — Which measurements matter most? ----
w = model.coef_[0]
top = np.argsort(np.abs(w))[::-1][:5]
for i in top:
    print(f"{data.feature_names[i]:<22} weight = {w[i]:+.2f}")

# ---- Step 9 — Pictures ----
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ConfusionMatrixDisplay.from_predictions(y_te, y_pred,
    display_labels=data.target_names, ax=ax[0],
    cmap="Oranges", colorbar=False)
RocCurveDisplay.from_predictions(y_te, proba, ax=ax[1])
ax[1].plot([0, 1], [0, 1], "k--")
plt.show()

# ---- Step 10 — Bonus: three classes with softmax (multinomial) ----
wine = load_wine()
Xw = StandardScaler().fit_transform(wine.data)
soft = LogisticRegression(max_iter=1000).fit(Xw, wine.target)
probs = soft.predict_proba(Xw[[68]])[0]
print("Softmax probabilities:", probs.round(3), "sum =", probs.sum().round(3))
