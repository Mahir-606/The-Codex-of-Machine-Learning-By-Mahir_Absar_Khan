# ---- Step 1 — Tools ----
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVC
from sklearn.metrics import classification_report, ConfusionMatrixDisplay

# ---- Step 2 — Look at the data ----
digits = load_digits()
X, y = digits.data, digits.target
print("Images:", X.shape, " labels:", np.unique(y))
fig, axes = plt.subplots(2, 8, figsize=(10, 2.8))
for ax, img, lab in zip(axes.ravel(), digits.images, y):
    ax.imshow(img, cmap="gray_r")
    ax.set_title(lab); ax.axis("off")
plt.show()

# ---- Step 3 — Split ----
X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=0)

# ---- Step 4 — Try three kernels with default settings ----
for kernel in ["linear", "poly", "rbf"]:
    clf = make_pipeline(StandardScaler(), SVC(kernel=kernel))
    clf.fit(X_tr, y_tr)
    print(f"{kernel:>6} kernel: test accuracy = {clf.score(X_te, y_te):.3f}")

# ---- Step 5 — Tune C and gamma for the RBF kernel ----
pipe = make_pipeline(StandardScaler(), SVC(kernel="rbf"))
grid = {"svc__C": [0.1, 1, 10, 100],
        "svc__gamma": [0.001, 0.01, 0.1]}
search = GridSearchCV(pipe, grid, cv=5, n_jobs=-1)
search.fit(X_tr, y_tr)
print("Best settings:", search.best_params_)
print("Best CV accuracy:", round(search.best_score_, 4))

# ---- Step 6 — Final exam ----
best = search.best_estimator_
y_pred = best.predict(X_te)
print("Test accuracy:", round((y_pred == y_te).mean(), 4))
svc = best.named_steps["svc"]
print("Support vectors used:", svc.n_support_.sum(), "of", len(X_tr))
print(classification_report(y_te, y_pred, digits=3))

# ---- Step 7 — Look at the mistakes ----
wrong = np.where(y_pred != y_te)[0]
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
ConfusionMatrixDisplay.from_predictions(y_te, y_pred, ax=ax[0],
    cmap="Oranges", colorbar=False)
ax[1].axis("off")
for k, i in enumerate(wrong[:6]):
    sub = ax[1].inset_axes([0.17*k, 0.3, 0.15, 0.4])
    sub.imshow(X_te[i].reshape(8, 8), cmap="gray_r")
    sub.set_title(f"true {y_te[i]}\nsaid {y_pred[i]}", fontsize=9)
    sub.axis("off")
plt.show()
