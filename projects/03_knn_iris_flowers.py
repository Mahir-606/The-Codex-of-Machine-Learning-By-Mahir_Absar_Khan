# ---- Step 1 — Tools ----
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline

# ---- Step 2 — Load the flowers ----
iris = load_iris()
X, y = iris.data, iris.target
print(iris.feature_names)
print(iris.target_names)
X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=0.3, stratify=y, random_state=1)

# ---- Step 3 — A first model with k = 5 ----
knn = make_pipeline(StandardScaler(),
                    KNeighborsClassifier(n_neighbors=5))
knn.fit(X_tr, y_tr)
print("Test accuracy (k=5):", round(knn.score(X_te, y_te), 3))

# ---- Step 4 — Choosing k with cross-validation ----
ks = range(1, 31)
scores = []
for k in ks:
    m = make_pipeline(StandardScaler(), KNeighborsClassifier(k))
    cv = cross_val_score(m, X_tr, y_tr, cv=5)
    scores.append(cv.mean())
best_k = ks[int(np.argmax(scores))]
print("Best k by cross-validation:", best_k)
plt.plot(ks, scores, marker="o")
plt.xlabel("k (number of neighbours)")
plt.ylabel("cross-validated accuracy")
plt.title("Choosing k")
plt.show()

# ---- Step 5 — Final model and a brand-new flower ----
final = make_pipeline(StandardScaler(),
                      KNeighborsClassifier(best_k))
final.fit(X_tr, y_tr)
print("Final test accuracy:", round(final.score(X_te, y_te), 3))
new_flower = [[6.3, 2.6, 4.9, 1.6]]
pred = final.predict(new_flower)[0]
print("New flower is:", iris.target_names[pred])
print("Vote shares:", final.predict_proba(new_flower).round(2))

# ---- Step 6 — Who were the neighbours? ----
scaler = final.named_steps["standardscaler"]
model = final.named_steps["kneighborsclassifier"]
dist, idx = model.kneighbors(scaler.transform(new_flower))
for d, i in zip(dist[0][:5], idx[0][:5]):
    print(f"distance {d:.2f} -> {iris.target_names[y_tr[i]]}")
