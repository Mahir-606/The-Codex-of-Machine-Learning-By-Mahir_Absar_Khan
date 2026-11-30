# ---- Step 1 — Tools ----
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# ---- Step 2 — Create 500 shoppers from a shopping mall ----
rng = np.random.default_rng(1)
groups = [
    (25, 20, 90), (25, 80, 80), (55, 50, 150),
    (90, 18, 90), (90, 82, 90)]
rows = []
for inc, spend, n in groups:
    rows.append(pd.DataFrame({
        "income": rng.normal(inc, 7, n),
        "spending": rng.normal(spend, 7, n)}))
df = pd.concat(rows, ignore_index=True)
df["spending"] = df["spending"].clip(1, 100)
df["income"] = df["income"].clip(lower=10)
print(df.describe().round(1))

# ---- Step 3 — Scale ----
X = StandardScaler().fit_transform(df)

# ---- Step 4 — How many clusters? Elbow and silhouette ----
ks = range(2, 11)
inertia, sil = [], []
for k in ks:
    km = KMeans(n_clusters=k, n_init=10, random_state=0).fit(X)
    inertia.append(km.inertia_)
    sil.append(silhouette_score(X, km.labels_))
best_k = ks[int(np.argmax(sil))]
print("Silhouette:", [round(float(s), 2) for s in sil])
print("Best k:", best_k)
fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
ax[0].plot(ks, inertia, "o-"); ax[0].set(title="Elbow", xlabel="k", ylabel="inertia")
ax[1].plot(ks, sil, "o-"); ax[1].set(title="Silhouette", xlabel="k", ylabel="score")
plt.show()

# ---- Step 5 — Final clustering and profiles ----
km = KMeans(n_clusters=best_k, n_init=10, random_state=0).fit(X)
df["cluster"] = km.labels_
profile = df.groupby("cluster").agg(
    income=("income", "mean"), spending=("spending", "mean"),
    size=("income", "size")).round(1)
print(profile)

# ---- Step 6 — Give each segment a business name ----
def name(r):
    inc = "High-income" if r.income > 70 else "Low-income" if r.income < 40 else "Mid-income"
    sp = "big spenders" if r.spending > 65 else "savers" if r.spending < 35 else "regulars"
    return f"{inc} {sp}"
profile["segment"] = profile.apply(name, axis=1)
print(profile[["segment", "size"]])

# ---- Step 7 — Picture the segments ----
centres = StandardScaler().fit(df[["income", "spending"]]).inverse_transform(km.cluster_centers_)
for c in range(best_k):
    part = df[df.cluster == c]
    plt.scatter(part.income, part.spending, s=12, label=profile.segment[c])
plt.scatter(*centres.T, marker="X", s=200, c="black", label="centres")
plt.xlabel("annual income ($1000s)"); plt.ylabel("spending score")
plt.legend(fontsize=8); plt.title("Customer segments")
plt.show()
