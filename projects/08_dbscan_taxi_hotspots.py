# ---- Step 1 — Tools ----
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import DBSCAN, KMeans
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import adjusted_rand_score

# ---- Step 2 — Simulate 1\,000 taxi pick-ups in a city (km coordinates) ----
rng = np.random.default_rng(7)
station = rng.normal([1.8, 6.2], 0.35, (250, 2))
t = rng.uniform(0, np.pi, 300)
river = np.c_[6 + 3*np.cos(t), 1 + 3*np.sin(t)]
river += rng.normal(0, 0.18, river.shape)
stadium = rng.normal([10.5, 6.5], 0.5, (200, 2))
random = rng.uniform([0, 0], [12, 8], (250, 2))
X = np.vstack([station, river, stadium, random])
truth = np.r_[[0]*250, [1]*300, [2]*200, [-1]*250]

# ---- Step 3 — Choose eps with the k-distance plot ----
min_pts = 10
nn = NearestNeighbors(n_neighbors=min_pts).fit(X)
dist, _ = nn.kneighbors(X)
kdist = np.sort(dist[:, -1])
plt.plot(kdist)
plt.axhline(0.45, ls="--", c="gray")
plt.xlabel("points sorted"); plt.ylabel("distance to 10th neighbour (km)")
plt.title("k-distance plot")
plt.show()

# ---- Step 4 — Try a few eps values ----
for eps in [0.2, 0.45, 1.0]:
    lab = DBSCAN(eps=eps, min_samples=min_pts).fit_predict(X)
    n_cl = len(set(lab)) - (1 if -1 in lab else 0)
    print(f"eps={eps:<4}: clusters={n_cl:2d}  noise={np.sum(lab==-1):3d}  "
          f"ARI={adjusted_rand_score(truth, lab):.3f}")

# ---- Step 5 — Final DBSCAN versus k-Means ----
db = DBSCAN(eps=0.45, min_samples=min_pts).fit(X)
lab_db = db.labels_
lab_km = KMeans(n_clusters=3, n_init=10, random_state=0).fit_predict(X)
print("ARI DBSCAN :", round(adjusted_rand_score(truth, lab_db), 3))
print("ARI k-Means:", round(adjusted_rand_score(truth, lab_km), 3))
print("Core points:", len(db.core_sample_indices_))
for c in sorted(set(lab_db) - {-1}):
    pts = X[lab_db == c]
    print(f"hotspot {c}: {len(pts)} pick-ups, centre {pts.mean(0).round(1)}")

# ---- Step 6 — Map both results ----
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for a, lab, title in [(ax[0], lab_km, "k-Means (k=3)"), (ax[1], lab_db, "DBSCAN")]:
    noise = lab == -1
    a.scatter(*X[noise].T, s=6, c="lightgray", label="noise")
    a.scatter(*X[~noise].T, s=8, c=lab[~noise], cmap="Dark2")
    a.set(title=title, xlabel="km east", ylabel="km north")
plt.show()
