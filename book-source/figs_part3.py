from figstyle import *
import numpy as np
from sklearn.datasets import make_blobs, make_moons
from sklearn.cluster import KMeans, DBSCAN
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors
rng = np.random.default_rng(5)
CL = [SANG, BLUE, OCHRE, PLUM, GREEN]
MK = ["o", "^", "s", "D", "v"]

def clusters(ax, X, lab, s=16):
    for k in np.unique(lab):
        if k == -1:
            ax.scatter(*X[lab == k].T, s=s, color=FAINT, marker="x", lw=1, label="noise")
        else:
            ax.scatter(*X[lab == k].T, s=s, color=CL[k % 5], marker=MK[k % 5], edgecolor=PARCH, lw=.5)

# ===== Ch9: k-means steps =====
X, _ = make_blobs(150, centers=[(0, 0), (4, 4), (0, 5)], cluster_std=.9, random_state=2)
C = np.array([[3.0, -1.0], [4.5, 1.0], [5.0, 5.5]])
fig, ax = plt.subplots(1, 4, figsize=(12, 3.2))
titles = ["1. Drop k = 3 random centres", "2. Each point joins its nearest centre", "3. Move each centre to its group's mean", "4. Repeat until nothing changes"]
for i, a_ in enumerate(ax):
    lab = np.argmin(((X[:, None] - C) ** 2).sum(-1), 1)
    if i == 0:
        a_.scatter(*X.T, s=12, color=INKSOFT)
    else:
        clusters(a_, X, lab, 12)
    a_.scatter(*C.T, marker="X", s=200, color=[SANG, BLUE, OCHRE], edgecolor=INK, lw=1.2, zorder=5)
    if i == 2:
        newC = np.array([X[lab == k].mean(0) for k in range(3)])
        for c0, c1 in zip(C, newC):
            a_.annotate("", c1, c0, arrowprops=dict(arrowstyle="->", color=INK, lw=1.4))
        C = newC
    if i == 3:
        for _ in range(10):
            lab = np.argmin(((X[:, None] - C) ** 2).sum(-1), 1); C = np.array([X[lab == k].mean(0) for k in range(3)])
        a_.cla(); clusters(a_, X, lab, 12); a_.scatter(*C.T, marker="X", s=200, color=[SANG, BLUE, OCHRE], edgecolor=INK, lw=1.2, zorder=5)
    a_.set(title=titles[i], xticks=[], yticks=[]); a_.title.set_fontsize(10.5)
fig.tight_layout(); save(fig, "c9_steps")

# ===== Ch9: elbow + silhouette =====
Xe, _ = make_blobs(400, centers=4, cluster_std=1.0, random_state=10)
ks = range(1, 10); inert = [KMeans(k, n_init=10, random_state=0).fit(Xe).inertia_ for k in ks]
sil = [silhouette_score(Xe, KMeans(k, n_init=10, random_state=0).fit_predict(Xe)) for k in range(2, 10)]
fig, ax = plt.subplots(1, 2, figsize=(10, 3.3))
ax[0].plot(ks, inert, "o-", color=SANG); ax[0].scatter([4], [inert[3]], s=220, facecolor="none", edgecolor=OCHRE, lw=2)
ax[0].annotate("the elbow: k = 4", (4, inert[3]), (5.2, inert[1] * .6), arrowprops=dict(arrowstyle="->", color=INKSOFT))
ax[0].set(xlabel="number of clusters k", ylabel="inertia (WCSS)", title="Elbow method")
ax[1].plot(range(2, 10), sil, "o-", color=BLUE); ax[1].set(xlabel="number of clusters k", ylabel="average silhouette", title="Silhouette: higher is better")
fig.tight_layout(); save(fig, "c9_elbow")

# ===== Ch9/10: where k-means fails =====
Xm, ym = make_moons(300, noise=.06, random_state=0)
fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
clusters(ax[0], Xm, KMeans(2, n_init=10, random_state=0).fit_predict(Xm)); ax[0].set(title="k-Means: cuts the moons with a straight border", xticks=[], yticks=[])
clusters(ax[1], Xm, DBSCAN(eps=.2, min_samples=5).fit_predict(Xm)); ax[1].set(title="DBSCAN: follows the dense shapes", xticks=[], yticks=[])
fig.tight_layout(); save(fig, "c10_moons")

# ===== Ch10: core / border / noise =====
P = np.array([[0, 0], [.6, .2], [.3, .7], [-.5, .4], [-.3, -.5], [.4, -.5], [1.15, .55], [2.6, 1.4], [-1.3, 1.6]])
eps = .8; nb = NearestNeighbors(radius=eps).fit(P)
cnt = np.array([len(i) for i in nb.radius_neighbors(P, return_distance=False)])
core = cnt >= 4
fig, ax = plt.subplots(figsize=(6, 4.2))
for i, p in enumerate(P):
    if core[i]:
        ax.add_patch(plt.Circle(p, eps, color=SANG, alpha=.07)); ax.add_patch(plt.Circle(p, eps, fill=False, color=SANG, lw=.6, ls="--"))
for i, p in enumerate(P):
    if core[i]: ax.scatter(*p, s=110, color=SANG, edgecolor=INK, zorder=4)
    elif any(np.linalg.norm(P[core] - p, axis=1) <= eps): ax.scatter(*p, s=110, color=OCHRE, marker="s", edgecolor=INK, zorder=4)
    else: ax.scatter(*p, s=110, color=FAINT, marker="X", zorder=4)
ax.scatter([], [], s=90, color=SANG, label="core point (≥ 4 neighbours within ε)")
ax.scatter([], [], s=90, color=OCHRE, marker="s", label="border point (near a core point)")
ax.scatter([], [], s=90, color=FAINT, marker="X", label="noise (alone)")
ax.annotate("", (0, 0) + np.array([eps, 0]), (0, 0), arrowprops=dict(arrowstyle="<->", color=INK)); ax.text(.25, -.12, "ε", fontsize=14)
ax.set(aspect="equal", xlim=(-2, 3.2), ylim=(-1.5, 2.2), xticks=[], yticks=[], title="DBSCAN's three kinds of points (minPts = 4)")
ax.legend(loc="lower right", fontsize=8.5); ax.grid(False)
save(fig, "c10_types")

# ===== Ch10: k-distance =====
Xd = np.vstack([make_blobs(250, centers=[(0, 0), (5, 5), (0, 6)], cluster_std=.6, random_state=3)[0], rng.uniform(-3, 8, (40, 2))])
d4 = np.sort(NearestNeighbors(n_neighbors=5).fit(Xd).kneighbors(Xd)[0][:, -1])
fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
ax[0].plot(d4, color=SANG); ax[0].axhline(.75, color=INKSOFT, ls="--"); ax[0].text(10, .85, "knee ≈ 0.75 → good ε", fontsize=10)
ax[0].set(xlabel="points sorted by distance", ylabel="distance to 4th neighbour", title="k-distance plot for choosing ε")
clusters(ax[1], Xd, DBSCAN(eps=.75, min_samples=5).fit_predict(Xd), 12); ax[1].legend(loc="lower right")
ax[1].set(title="DBSCAN with ε = 0.75: three clusters + noise", xticks=[], yticks=[])
fig.tight_layout(); save(fig, "c10_kdist")

# ===== Ch11: PCA axes =====
Z = rng.multivariate_normal([0, 0], [[3, 2.2], [2.2, 2.2]], 120)
Zc = Z - Z.mean(0); vals, vecs = np.linalg.eigh(np.cov(Zc.T)); o = np.argsort(vals)[::-1]; vals, vecs = vals[o], vecs[:, o]
vecs[:, 0] *= np.sign(vecs[0, 0]); vecs[:, 1] *= np.sign(vecs[1, 1])
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].scatter(*Zc.T, s=14, color=BLUE, alpha=.8)
for v, l, c, nm in zip(vecs.T, vals, [SANG, OCHRE], ["PC1", "PC2"]):
    ax[0].annotate("", v * 2.2 * np.sqrt(l), (0, 0), arrowprops=dict(arrowstyle="-|>", color=c, lw=2.6, mutation_scale=18))
    ax[0].text(*(v * 2.45 * np.sqrt(l)), nm, color=c, fontsize=13, ha="center")
ax[0].set(aspect="equal", title="PC1 points along the biggest spread", xlabel="feature 1", ylabel="feature 2", xlim=(-6, 6), ylim=(-5, 5))
proj = (Zc @ vecs[:, 0])[:, None] * vecs[:, 0]
for a0, a1 in zip(Zc[::3], proj[::3]): ax[1].plot([a0[0], a1[0]], [a0[1], a1[1]], color=FAINT, lw=.8)
ax[1].scatter(*Zc.T, s=12, color=BLUE, alpha=.5); ax[1].scatter(*proj.T, s=14, color=SANG, zorder=4)
t = np.linspace(-6, 6, 2); ax[1].plot(t * vecs[0, 0], t * vecs[1, 0], color=SANG, lw=1)
ax[1].set(aspect="equal", title="Projecting onto PC1: 2 numbers become 1", xlim=(-6, 6), ylim=(-5, 5))
fig.tight_layout(); save(fig, "c11_axes")
print("part3 figs done")
