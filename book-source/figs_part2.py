from figstyle import *
import numpy as np
from matplotlib.colors import ListedColormap
from sklearn.datasets import make_moons, make_blobs, make_classification, load_diabetes
from sklearn.linear_model import LogisticRegression, Ridge, Lasso
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
rng = np.random.default_rng(3)
CM2 = ListedColormap(["#C9D8EC", "#EDC9BF"])  # light blue / light sanguine regions

def regions(ax, model, X, h=300, pad=.6, cmap=CM2, alpha=.8):
    x0, x1 = X[:, 0].min() - pad, X[:, 0].max() + pad
    y0, y1 = X[:, 1].min() - pad, X[:, 1].max() + pad
    xx, yy = np.meshgrid(np.linspace(x0, x1, h), np.linspace(y0, y1, h))
    Z = model.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
    ax.contourf(xx, yy, Z, alpha=alpha, cmap=cmap, levels=len(np.unique(Z)) - 1 if len(np.unique(Z)) > 2 else [-.5, .5, 1.5])
    ax.set(xlim=(x0, x1), ylim=(y0, y1))

def pts(ax, X, y, s=20):
    ax.scatter(*X[y == 0].T, s=s, color=BLUE, marker="o", edgecolor=PARCH, lw=.6, label="class 0")
    ax.scatter(*X[y == 1].T, s=s + 4, color=SANG, marker="^", edgecolor=PARCH, lw=.6, label="class 1")

# ===== Ch3: residuals =====
x = rng.uniform(1, 9, 12); y = 1 + 0.9 * x + rng.normal(0, 1.1, 12)
w, b = np.polyfit(x, y, 1)
fig, ax = plt.subplots(figsize=(5.6, 3.6))
for xi, yi in zip(x, y):
    ax.plot([xi, xi], [yi, w * xi + b], color=OCHRE, lw=1.4)
ax.scatter(x, y, color=BLUE, zorder=3, s=30, label=r"true value $y_i$")
ax.plot([0, 10], [b, w * 10 + b], color=SANG, label=r"model $\hat y = wx+b$")
ax.plot([], [], color=OCHRE, label=r"error (residual) $\hat y_i - y_i$")
ax.legend(loc="upper left"); ax.set(xlabel="x", ylabel="y", title="Residuals: the vertical gaps we want to shrink")
save(fig, "c3_resid")

# ===== Ch3: cost surface and GD path =====
X0 = rng.uniform(-2, 2, 40); Y0 = 2 * X0 + 1 + rng.normal(0, .5, 40)
W, B = np.meshgrid(np.linspace(-1, 5, 200), np.linspace(-2, 4, 200))
Jm = ((W[..., None] * X0 + B[..., None] - Y0) ** 2).mean(-1) / 2
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
from mpl_toolkits.mplot3d import Axes3D  # noqa
ax[0].remove(); a3 = fig.add_subplot(1, 2, 1, projection="3d")
a3.plot_surface(W, B, Jm, cmap="copper", alpha=.85, lw=0, rstride=5, cstride=5)
a3.set(xlabel="w", ylabel="b", zlabel="J"); a3.set_title("The cost 'bowl' J(w, b)"); a3.view_init(30, -60)
a3.xaxis.pane.fill = a3.yaxis.pane.fill = a3.zaxis.pane.fill = False
cs = ax[1].contour(W, B, Jm, levels=18, cmap="copper", linewidths=.9)
wv, bv, path = -0.5, 3.5, []
for _ in range(25):
    e = wv * X0 + bv - Y0; path.append((wv, bv))
    wv -= .25 * (e * X0).mean(); bv -= .25 * e.mean()
path = np.array(path)
ax[1].plot(*path.T, "o-", color=SANG, ms=4, lw=1.2, mec=PARCH)
ax[1].scatter([path[-1, 0]], [path[-1, 1]], marker="*", s=200, color=OCHRE, zorder=5)
ax[1].set(xlabel="w", ylabel="b", title="Seen from above: gradient descent path"); ax[1].grid(False)
fig.tight_layout(); save(fig, "c3_bowl")

# ===== Ch3: polynomial =====
xp = np.sort(rng.uniform(-3, 3, 30)); yp = 0.5 * xp ** 2 - xp + 1 + rng.normal(0, .6, 30)
g = np.linspace(-3.2, 3.2, 200)
fig, ax = plt.subplots(figsize=(5.6, 3.5))
ax.scatter(xp, yp, color=BLUE, s=22, zorder=3)
ax.plot(g, np.polyval(np.polyfit(xp, yp, 1), g), color=INKSOFT, ls="--", label="degree 1: a straight line")
ax.plot(g, np.polyval(np.polyfit(xp, yp, 2), g), color=SANG, label=r"degree 2: $w_1x + w_2x^2 + b$")
ax.legend(); ax.set(title="Polynomial regression bends the line", xlabel="x", ylabel="y")
save(fig, "c3_poly")

# ===== Ch3: ridge / lasso paths =====
d = load_diabetes(); Xd = StandardScaler().fit_transform(d.data); yd = d.target
alphas = np.logspace(-2, 4, 60); rc = [Ridge(alpha=a).fit(Xd, yd).coef_ for a in alphas]
alphas_l = np.logspace(-2, 1.8, 60); lc = [Lasso(alpha=a, max_iter=20000).fit(Xd, yd).coef_ for a in alphas_l]
fig, ax = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
cols = [SANG, BLUE, OCHRE, PLUM, GREEN, INKSOFT, SANG, BLUE, OCHRE, PLUM]
for j in range(10):
    ls = "-" if j < 5 else "--"
    ax[0].plot(alphas, np.array(rc)[:, j], color=cols[j], ls=ls, lw=1.4)
    ax[1].plot(alphas_l, np.array(lc)[:, j], color=cols[j], ls=ls, lw=1.4)
ax[0].set(xscale="log", title="Ridge (L2): weights shrink smoothly", xlabel=r"penalty strength $\lambda$", ylabel="weight value")
ax[1].set(xscale="log", title="Lasso (L1): weights hit exactly zero", xlabel=r"penalty strength $\lambda$")
fig.tight_layout(); save(fig, "c3_ridge")

# ===== Ch4: sigmoid =====
z = np.linspace(-8, 8, 300); s = 1 / (1 + np.exp(-z))
fig, ax = plt.subplots(figsize=(6, 3.4))
ax.plot(z, s, color=SANG, lw=2.4)
ax.axhline(.5, color=INKSOFT, ls="--", lw=.9); ax.axvline(0, color=INKSOFT, lw=.8)
ax.axhline(1, color=FAINT, lw=.8); ax.axhline(0, color=FAINT, lw=.8)
ax.scatter([0], [.5], color=INK, zorder=4)
ax.annotate(r"$z=0 \Rightarrow \sigma(z)=0.5$", (0, .5), (1.2, .3), arrowprops=dict(arrowstyle="->", color=INKSOFT))
ax.text(4.2, .86, "very sure: class 1", fontproperties=fell(11)); ax.text(-7.8, .1, "very sure: class 0", fontproperties=fell(11))
ax.set(xlabel=r"score $z = w\cdot x + b$", ylabel=r"probability $\sigma(z)$", title=r"The sigmoid squashes any number into (0, 1)")
save(fig, "c4_sigmoid")

# ===== Ch4: why not a straight line =====
hrs = np.r_[rng.uniform(0, 4, 15), rng.uniform(3, 10, 15), [18, 19, 20]]
lab = np.r_[np.zeros(15), np.ones(18)]
fig, ax = plt.subplots(1, 2, figsize=(10, 3.2), sharey=True)
for a_ in ax: a_.scatter(hrs, lab, color=BLUE, s=24, zorder=3); a_.set(xlabel="hours studied", ylim=(-.4, 1.4))
cl = np.polyfit(hrs, lab, 1); gg = np.linspace(0, 20, 200)
ax[0].plot(gg, np.polyval(cl, gg), color=INKSOFT, ls="--"); ax[0].set(title="A straight line gives 'probabilities' > 1 and < 0", ylabel="pass (1) / fail (0)")
lr_ = LogisticRegression(C=100).fit(hrs.reshape(-1, 1), lab)
ax[1].plot(gg, lr_.predict_proba(gg.reshape(-1, 1))[:, 1], color=SANG); ax[1].set(title="An S-curve stays between 0 and 1")
fig.tight_layout(); save(fig, "c4_whynot")

# ===== Ch4: log-loss =====
p = np.linspace(.005, .995, 300)
fig, ax = plt.subplots(figsize=(6, 3.4))
ax.plot(p, -np.log(p), color=SANG, label=r"true $y=1$: loss $=-\ln(\hat p)$")
ax.plot(p, -np.log(1 - p), color=BLUE, ls="--", label=r"true $y=0$: loss $=-\ln(1-\hat p)$")
ax.set(ylim=(0, 5), xlabel=r"predicted probability $\hat p$ of class 1", ylabel="loss", title="Log-loss: confident and wrong = huge penalty")
ax.legend(loc="upper center"); save(fig, "c4_logloss")

# ===== Ch4: 2D boundary with probability shading =====
Xc, yc = make_blobs(120, centers=[(-1.5, -1), (1.5, 1.2)], cluster_std=1.1, random_state=2)
m = LogisticRegression().fit(Xc, yc)
xx, yy = np.meshgrid(np.linspace(-5, 5, 300), np.linspace(-4.5, 5, 300))
P = m.predict_proba(np.c_[xx.ravel(), yy.ravel()])[:, 1].reshape(xx.shape)
fig, ax = plt.subplots(figsize=(5.6, 4.2))
from matplotlib.colors import LinearSegmentedColormap
cmd = LinearSegmentedColormap.from_list("d", ["#9DB7DA", "#F3EAD3", "#E2A796"])
cf = ax.contourf(xx, yy, P, levels=20, cmap=cmd, alpha=.9)
ax.contour(xx, yy, P, levels=[.5], colors=INK, linewidths=1.6)
pts(ax, Xc, yc); ax.legend(loc="upper left")
fig.colorbar(cf, ax=ax, label="P(class 1)", ticks=[0, .25, .5, .75, 1]); ax.grid(False)
ax.set(title=r"Decision boundary: where $P = 0.5$", xlabel=r"$x_1$", ylabel=r"$x_2$")
save(fig, "c4_boundary")

# ===== Ch4: softmax =====
scores = np.array([2.0, 1.0, 0.1]); sm = np.exp(scores) / np.exp(scores).sum()
fig, ax = plt.subplots(1, 2, figsize=(9, 2.9))
names = ["cat", "dog", "bird"]
ax[0].bar(names, scores, color=[SANG, BLUE, OCHRE], width=.55); ax[0].set(title="Raw scores z (any number)")
ax[1].bar(names, sm, color=[SANG, BLUE, OCHRE], width=.55); ax[1].set(title="After softmax: probabilities (sum = 1)", ylim=(0, 1))
for i, v in enumerate(scores): ax[0].text(i, v + .05, f"{v:.1f}", ha="center")
for i, v in enumerate(sm): ax[1].text(i, v + .03, f"{v:.2f}", ha="center")
fig.tight_layout(); save(fig, "c4_softmax")

# ===== Ch4: ROC =====
from sklearn.metrics import roc_curve, auc
Xr, yr = make_classification(600, 6, n_informative=4, class_sep=0.9, random_state=4, flip_y=.03)
pr = LogisticRegression().fit(Xr[:400], yr[:400]).predict_proba(Xr[400:])[:, 1]
fpr, tpr, thr = roc_curve(yr[400:], pr)
fig, ax = plt.subplots(figsize=(4.6, 4.2))
ax.plot(fpr, tpr, color=SANG, label=f"our model (AUC = {auc(fpr, tpr):.2f})")
ax.fill_between(fpr, tpr, color=SANG, alpha=.08)
ax.plot([0, 1], [0, 1], color=INKSOFT, ls="--", label="random guessing (AUC = 0.5)")
ax.set(xlabel="False Positive Rate", ylabel="True Positive Rate (recall)", title="ROC curve", aspect="equal")
ax.legend(loc="lower right", fontsize=8.5); save(fig, "c4_roc")

# ===== Ch5: k-NN voting =====
red = np.array([[0.9, 0.3], [-0.4, 1.0], [2.6, 2.3], [3.0, 1.2], [2.2, 3.0], [3.4, 2.6], [1.0, 3.4]])
blue = np.array([[-0.9, -0.7], [-1.5, 0.6], [0.4, -1.6], [-1.3, -1.4], [1.3, -1.3], [-2.4, -0.4], [-0.6, -2.4], [-2.8, 1.6], [-2.2, -2.3]])
Xk = np.vstack([blue, red]); yk = np.r_[np.zeros(len(blue)), np.ones(len(red))].astype(int)
q = np.array([0.0, 0.0]); dd = np.sqrt(((Xk - q) ** 2).sum(1)); order = np.argsort(dd)
fig, ax = plt.subplots(figsize=(5.4, 4.6))
pts(ax, Xk, yk, s=40)
for k, col, ls in [(3, SANG, "-"), (7, BLUE, "--")]:
    r = dd[order[k - 1]] + .12
    ax.add_patch(plt.Circle(q, r, fill=False, color=col, ls=ls, lw=1.6))
    v1 = yk[order[:k]].sum(); win = "red" if v1 > k - v1 else "blue"
    ty = q[1] + r + .12 if k == 3 else q[1] - r - .42
    ax.text(q[0], ty, f"k={k}: {k - v1} blue vs {v1} red -> {win}", color=col, fontsize=10, ha="center",
            bbox=dict(fc=PARCH, ec="none", alpha=.85, pad=1))
ax.scatter(*q, marker="*", s=260, color=OCHRE, edgecolor=INK, zorder=5, label="new point ?")
ax.set(aspect="equal", title="Who are my nearest neighbours?", xlabel=r"$x_1$", ylabel=r"$x_2$", xlim=(-3.3, 4), ylim=(-3.2, 4)); ax.legend(loc="upper right", fontsize=9)
save(fig, "c5_vote")

# ===== Ch5: effect of k =====
Xm, ym = make_moons(200, noise=.3, random_state=1)
fig, ax = plt.subplots(1, 3, figsize=(11, 3.3))
for a_, k, t in zip(ax, [1, 15, 100], ["k = 1: jagged (overfits)", "k = 15: smooth and sensible", "k = 100: too smooth (underfits)"]):
    regions(a_, KNeighborsClassifier(k).fit(Xm, ym), Xm); pts(a_, Xm, ym, s=12)
    a_.set(title=t, xticks=[], yticks=[]); a_.grid(False)
fig.tight_layout(); save(fig, "c5_k")

# ===== Ch6: Gaussian NB =====
fig, ax = plt.subplots(figsize=(6.4, 3.3))
hh = np.linspace(140, 200, 300)
gpdf = lambda x, m, s: np.exp(-(x - m) ** 2 / (2 * s * s)) / (s * np.sqrt(2 * np.pi))
ax.plot(hh, gpdf(hh, 162, 6), color=BLUE, label="basketball: NO  (mean 162, sd 6)")
ax.plot(hh, gpdf(hh, 181, 7), color=SANG, ls="--", label="basketball: YES (mean 181, sd 7)")
ax.axvline(175, color=INK, lw=1); ax.text(175.5, .058, "new student: 175 cm", fontsize=9.5)
for m_, s_, c_ in [(162, 6, BLUE), (181, 7, SANG)]:
    ax.scatter([175], [gpdf(175, m_, s_)], color=c_, zorder=4, s=40)
ax.set(xlabel="height (cm)", ylabel="likelihood", title="Gaussian Naive Bayes: how typical is this height for each class?", ylim=(0, .075))
ax.legend(loc="upper left", fontsize=8.5); save(fig, "c6_gauss")

# ===== Ch7: entropy & gini =====
pp = np.linspace(.001, .999, 300)
ent = -(pp * np.log2(pp) + (1 - pp) * np.log2(1 - pp)); gini = 1 - pp ** 2 - (1 - pp) ** 2
fig, ax = plt.subplots(figsize=(5.8, 3.3))
ax.plot(pp, ent, color=SANG, label="Entropy"); ax.plot(pp, gini, color=BLUE, ls="--", label="Gini impurity")
ax.text(.5, 1.03, "50/50 mix: most impure", ha="center", fontproperties=fell(11))
ax.text(.02, .08, "pure", fontproperties=fell(11)); ax.text(.9, .08, "pure", fontproperties=fell(11))
ax.set(xlabel="fraction of class 1 in the box (p)", ylabel="impurity", ylim=(0, 1.15), title="Measuring how mixed a group is"); ax.legend(loc="center right")
save(fig, "c7_impurity")

# ===== Ch7: axis-aligned splits =====
Xt, yt = make_moons(220, noise=.32, random_state=5)
fig, ax = plt.subplots(1, 2, figsize=(10, 3.7))
for a_, depth, t in zip(ax, [2, None], ["max depth = 2: a few clean cuts", "no depth limit: carves around every point"]):
    regions(a_, DecisionTreeClassifier(max_depth=depth, random_state=0).fit(Xt, yt), Xt); pts(a_, Xt, yt, s=14)
    a_.set(title=t, xticks=[], yticks=[]); a_.grid(False)
fig.tight_layout(); save(fig, "c7_splits")

# ===== Ch8: max margin =====
Xs, ys = make_blobs(40, centers=[(-2, -1.5), (2, 1.5)], cluster_std=.8, random_state=8)
svm = SVC(kernel="linear", C=1000).fit(Xs, ys)
fig, ax = plt.subplots(figsize=(5.6, 4.3))
xx, yy = np.meshgrid(np.linspace(-5, 5, 300), np.linspace(-5, 5, 300))
Zs = svm.decision_function(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
ax.contour(xx, yy, Zs, levels=[-1, 0, 1], colors=[INKSOFT, INK, INKSOFT], linestyles=["--", "-", "--"], linewidths=[1, 2, 1])
ax.contourf(xx, yy, Zs, levels=[-1, 1], colors=[OCHRE], alpha=.15)
pts(ax, Xs, ys, s=30)
ax.scatter(*svm.support_vectors_.T, s=170, facecolor="none", edgecolor=OCHRE, lw=2, label="support vectors")
ax.legend(loc="upper left", fontsize=9); ax.grid(False)
ax.text(1.2, -3.8, "the 'street' (margin)", fontproperties=fell(12), color=OCHRE)
ax.set(title="SVM: the widest street between the classes", xlabel=r"$x_1$", ylabel=r"$x_2$", xlim=(-5, 5), ylim=(-5, 5))
save(fig, "c8_margin")

# ===== Ch8: C effect =====
Xo, yo = make_blobs(80, centers=[(-1.2, -1), (1.2, 1)], cluster_std=1.2, random_state=11)
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
for a_, C, t in zip(ax, [0.02, 100], ["small C: wide street, some mistakes allowed", "large C: narrow street, few mistakes allowed"]):
    sv = SVC(kernel="linear", C=C).fit(Xo, yo)
    xx, yy = np.meshgrid(np.linspace(-5, 5, 300), np.linspace(-5, 5, 300))
    Zo = sv.decision_function(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
    a_.contourf(xx, yy, Zo, levels=[-1, 1], colors=[OCHRE], alpha=.15)
    a_.contour(xx, yy, Zo, levels=[-1, 0, 1], colors=[INKSOFT, INK, INKSOFT], linestyles=["--", "-", "--"])
    pts(a_, Xo, yo, s=16); a_.set(title=t, xticks=[], yticks=[], xlim=(-5, 5), ylim=(-5, 5)); a_.grid(False)
fig.tight_layout(); save(fig, "c8_C")

# ===== Ch8: kernel trick 1D -> 2D =====
x1 = np.r_[rng.uniform(-1.4, 1.4, 12), rng.uniform(2, 3.2, 6), rng.uniform(-3.2, -2, 6)]
l1 = np.r_[np.zeros(12), np.ones(12)].astype(int)
fig, ax = plt.subplots(1, 2, figsize=(10, 3.2))
ax[0].scatter(x1[l1 == 0], np.zeros(12), color=BLUE, s=40); ax[0].scatter(x1[l1 == 1], np.zeros(12), color=SANG, marker="^", s=46)
ax[0].set(title="1-D: no single cut separates red from blue", yticks=[], xlabel="x", ylim=(-1, 1))
ax[1].scatter(x1[l1 == 0], x1[l1 == 0] ** 2, color=BLUE, s=40); ax[1].scatter(x1[l1 == 1], x1[l1 == 1] ** 2, color=SANG, marker="^", s=46)
ax[1].axhline(3, color=INK, lw=1.6); ax[1].text(-1.4, 3.35, "now a straight line works!", fontproperties=fell(11))
ax[1].set(title=r"Add a new feature $x^2$: lift the points", xlabel="x", ylabel=r"$x^2$")
fig.tight_layout(); save(fig, "c8_lift")

# ===== Ch8: RBF gamma =====
Xm2, ym2 = make_moons(150, noise=.22, random_state=3)
fig, ax = plt.subplots(1, 3, figsize=(11, 3.2))
for a_, gmm, t in zip(ax, [0.1, 2, 60], [r"$\gamma$ = 0.1: almost linear", r"$\gamma$ = 2: follows the moons", r"$\gamma$ = 60: islands around points"]):
    regions(a_, SVC(kernel="rbf", gamma=gmm, C=1).fit(Xm2, ym2), Xm2); pts(a_, Xm2, ym2, s=12)
    a_.set(title=t, xticks=[], yticks=[]); a_.grid(False)
fig.tight_layout(); save(fig, "c8_gamma")

# ===== Ch8: hinge loss =====
mm = np.linspace(-2.5, 3, 300)
fig, ax = plt.subplots(figsize=(5.8, 3.2))
ax.plot(mm, np.maximum(0, 1 - mm), color=SANG, label=r"hinge loss $\max(0,\ 1 - y\,f(x))$")
ax.plot(mm, np.log(1 + np.exp(-mm)) / np.log(2), color=BLUE, ls="--", label="log-loss (logistic regression)")
ax.plot(mm, (mm < 0).astype(float), color=INKSOFT, ls=":", label="0–1 loss (right / wrong)")
ax.axvline(1, color=FAINT, lw=.8); ax.text(1.05, 2.6, "safely outside\nthe margin: 0 loss", fontsize=9)
ax.set(xlabel=r"$y\,f(x)$  (positive = correct side)", ylabel="loss", ylim=(0, 3.5), title="Hinge loss"); ax.legend(fontsize=8.5)
save(fig, "c8_hinge")
print("part2 figs done")
