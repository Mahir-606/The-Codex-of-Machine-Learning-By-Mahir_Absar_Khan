# ---- Step 1 — Tools ----
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

# ---- Step 2 — Data ----
X, y = load_digits(return_X_y=True)
print("Original size:", X.shape)

# ---- Step 3 — Squash 64 dimensions into 2 to *see* the data ----
pca2 = PCA(n_components=2)
Z = pca2.fit_transform(X)
print("Variance kept by 2 PCs:", pca2.explained_variance_ratio_.sum().round(3))
sc = plt.scatter(Z[:, 0], Z[:, 1], c=y, cmap="tab10", s=8)
plt.colorbar(sc, label="digit")
plt.xlabel("PC1"); plt.ylabel("PC2"); plt.title("1 797 digits in 2-D")
plt.show()

# ---- Step 4 — How many components do we really need? ----
pca = PCA().fit(X)
cum = np.cumsum(pca.explained_variance_ratio_)
k95 = int(np.argmax(cum >= 0.95)) + 1
print("Components for 95% variance:", k95)
plt.plot(range(1, 65), cum, marker=".")
plt.axhline(0.95, ls="--", c="gray"); plt.axvline(k95, ls=":", c="gray")
plt.xlabel("number of components"); plt.ylabel("cumulative variance explained")
plt.title("How much information do k components keep?")
plt.show()

# ---- Step 5 — Compress and rebuild images ----
fig, axes = plt.subplots(4, 6, figsize=(9, 6))
for row, k in enumerate([2, 10, k95, 64]):
    p = PCA(n_components=k).fit(X)
    rebuilt = p.inverse_transform(p.transform(X[:6]))
    for col in range(6):
        axes[row, col].imshow(rebuilt[col].reshape(8, 8), cmap="gray_r")
        axes[row, col].axis("off")
    axes[row, 0].set_title(f"k = {k}", loc="left", fontsize=10)
plt.show()

# ---- Step 6 — Does a classifier still work on compressed data? ----
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=0)
sc = StandardScaler().fit(X_tr)
X_tr_s, X_te_s = sc.transform(X_tr), sc.transform(X_te)
for k in [5, 10, 20, 64]:
    p = PCA(n_components=k).fit(X_tr_s)
    clf = LogisticRegression(max_iter=3000).fit(p.transform(X_tr_s), y_tr)
    acc = clf.score(p.transform(X_te_s), y_te)
    print(f"{k:2d} components -> test accuracy {acc:.3f}")
