from figstyle import *
import numpy as np
from matplotlib.colors import ListedColormap
from sklearn.datasets import make_moons, make_classification
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
from sklearn.model_selection import validation_curve, learning_curve
rng = np.random.default_rng(11)
CM2 = ListedColormap(["#C9D8EC", "#EDC9BF"])

def regions(ax, model, X, h=250, pad=.5):
    x0, x1 = X[:, 0].min() - pad, X[:, 0].max() + pad; y0, y1 = X[:, 1].min() - pad, X[:, 1].max() + pad
    xx, yy = np.meshgrid(np.linspace(x0, x1, h), np.linspace(y0, y1, h))
    Z = model.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
    ax.contourf(xx, yy, Z, levels=[-.5, .5, 1.5], cmap=CM2, alpha=.85); ax.set(xlim=(x0, x1), ylim=(y0, y1))
def pts(ax, X, y, s=16, sizes=None):
    s0 = s if sizes is None else sizes[y == 0]; s1 = s if sizes is None else sizes[y == 1]
    ax.scatter(*X[y == 0].T, s=s0, color=BLUE, marker="o", edgecolor=PARCH, lw=.5)
    ax.scatter(*X[y == 1].T, s=s1, color=SANG, marker="^", edgecolor=PARCH, lw=.5)

# ===== Ch12: activation functions =====
z = np.linspace(-5, 5, 400)
acts = [("Sigmoid", 1 / (1 + np.exp(-z)), r"$\frac{1}{1+e^{-z}}$  range (0, 1)"),
        ("Tanh", np.tanh(z), r"$\tanh z$  range (−1, 1)"),
        ("ReLU", np.maximum(0, z), r"$\max(0, z)$  range [0, ∞)"),
        ("Leaky ReLU", np.where(z > 0, z, .1 * z), r"$\max(0.1z, z)$")]
fig, ax = plt.subplots(1, 4, figsize=(12, 2.9))
for a_, (t, f, form) in zip(ax, acts):
    a_.plot(z, f, color=SANG, lw=2.2); a_.plot(z, np.gradient(f, z), color=BLUE, ls="--", lw=1.3)
    a_.axhline(0, color=FAINT, lw=.8); a_.axvline(0, color=FAINT, lw=.8)
    a_.set_title(t); a_.text(.5, -.25, form, transform=a_.transAxes, ha="center", fontsize=11)
    if t in ("ReLU", "Leaky ReLU"): a_.set_ylim(-1.2, 5)
ax[0].plot([], [], color=SANG, label="function"); ax[0].plot([], [], color=BLUE, ls="--", label="its slope"); ax[0].legend(loc="upper left", fontsize=8)
fig.tight_layout(); save(fig, "c12_act")

# ===== Ch12: XOR =====
Xx = np.array([[0, 0], [0, 1], [1, 0], [1, 1]]); yx = np.array([0, 1, 1, 0])
Xn = np.repeat(Xx, 30, 0) + rng.normal(0, .12, (120, 2)); yn = np.repeat(yx, 30)
fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
pts(ax[0], Xn, yn); ax[0].plot([-.4, 1.4], [1.3, -.3], color=INKSOFT, ls="--"); ax[0].plot([-.4, 1.4], [.4, 1.5], color=INKSOFT, ls=":")
ax[0].set(title="XOR: no single straight line works", xticks=[0, 1], yticks=[0, 1], xlim=(-.4, 1.4), ylim=(-.4, 1.4))
mlp = MLPClassifier((8,), activation="tanh", max_iter=4000, random_state=1).fit(Xn, yn)
regions(ax[1], mlp, Xn, pad=.4); pts(ax[1], Xn, yn); ax[1].set(title="A network with one hidden layer solves it", xticks=[0, 1], yticks=[0, 1])
fig.tight_layout(); save(fig, "c12_xor")

# ===== Ch12: loss curves / early stopping =====
ep = np.arange(1, 101)
tr = 1.4 * np.exp(-ep / 14) + .08 + rng.normal(0, .008, 100)
va = 1.4 * np.exp(-ep / 14) + .22 + .0028 * np.maximum(0, ep - 30) ** 1.25 / 3 + rng.normal(0, .012, 100)
best = int(np.argmin(va)) + 1
fig, ax = plt.subplots(figsize=(6.2, 3.4))
ax.plot(ep, tr, color=BLUE, label="training loss"); ax.plot(ep, va, color=SANG, label="validation loss")
ax.axvline(best, color=INK, ls="--", lw=1); ax.text(best + 2, 1.0, f"early stopping\n(best epoch ≈ {best})", fontsize=10)
ax.text(70, .55, "overfitting zone", fontproperties=fell(12), color=SANG)
ax.set(xlabel="epoch", ylabel="loss", title="Training vs validation loss", ylim=(0, 1.6)); ax.legend()
save(fig, "c12_curves")

# ===== Ch12: optimisers on an elongated bowl =====
f = lambda w: 0.5 * (w[0] ** 2 / 9 + w[1] ** 2 * 4)
g = lambda w: np.array([w[0] / 9, w[1] * 4])
def run(kind, steps=40):
    w = np.array([-8.0, 2.0]); v = np.zeros(2); m = np.zeros(2); s = np.zeros(2); path = [w.copy()]
    for t in range(1, steps + 1):
        gr = g(w)
        if kind == "sgd": w = w - .45 * gr
        if kind == "mom": v = .7 * v + gr; w = w - .09 * v
        if kind == "adam":
            m = .9 * m + .1 * gr; s = .999 * s + .001 * gr ** 2
            w = w - .6 * (m / (1 - .9 ** t)) / (np.sqrt(s / (1 - .999 ** t)) + 1e-8)
        path.append(w.copy())
    return np.array(path)
W1, W2 = np.meshgrid(np.linspace(-9, 3, 200), np.linspace(-3, 3, 200))
fig, ax = plt.subplots(figsize=(7.5, 3.4))
ax.contour(W1, W2, f([W1, W2]), levels=14, cmap="copper", linewidths=.7)
for k, c, nm in [("sgd", BLUE, "plain gradient descent (zig-zags)"), ("mom", OCHRE, "momentum (rolls through)"), ("adam", SANG, "Adam (adapts each step size)")]:
    p = run(k); ax.plot(*p.T, "o-", color=c, ms=3, lw=1.3, label=nm)
ax.scatter([0], [0], marker="*", s=220, color=GREEN, zorder=5)
ax.set(title="Three optimisers walking to the minimum (green star)", xlabel=r"$w_1$", ylabel=r"$w_2$"); ax.legend(fontsize=8.5, loc="lower right"); ax.grid(False)
save(fig, "c12_optim")

# ===== Ch13: grid vs random search =====
fig, ax = plt.subplots(1, 2, figsize=(9, 4))
imp = lambda x: np.exp(-((x - .63) ** 2) / .01)
gx, gy = np.meshgrid(np.linspace(.1, .9, 3), np.linspace(.1, .9, 3)); rx, ry = rng.uniform(0, 1, 9), rng.uniform(0, 1, 9)
for a_, (px, py), t in zip(ax, [(gx.ravel(), gy.ravel()), (rx, ry)], ["Grid search: only 3 distinct values tried", "Random search: 9 distinct values tried"]):
    a_.scatter(px, py, s=60, color=SANG, zorder=4, edgecolor=INK)
    xs = np.linspace(0, 1, 200); a_.plot(xs, -0.12 + 0.1 * imp(xs), color=BLUE, clip_on=False)
    for xv in px: a_.plot([xv, xv], [-0.12, -0.02], color=SANG, lw=.8, clip_on=False)
    a_.set(xlim=(0, 1), ylim=(0, 1), title=t, xlabel="important setting →", ylabel="unimportant setting →", xticks=[], yticks=[])
    a_.text(.02, .93, "score depends mostly on the x-axis", fontsize=8.5, color=INKSOFT)
fig.tight_layout(); save(fig, "c13_search")

# ===== Ch13: validation & learning curves =====
Xc, yc = make_classification(600, 12, n_informative=5, flip_y=.1, random_state=2)
depths = np.arange(1, 16)
trs, vas = validation_curve(DecisionTreeClassifier(random_state=0), Xc, yc, param_name="max_depth", param_range=depths, cv=5)
sizes, ltr, lva = learning_curve(DecisionTreeClassifier(max_depth=5, random_state=0), Xc, yc, cv=5, train_sizes=np.linspace(.1, 1, 8))
fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
ax[0].plot(depths, trs.mean(1), "o-", color=BLUE, ms=4, label="training score"); ax[0].plot(depths, vas.mean(1), "s-", color=SANG, ms=4, label="validation score")
bd = depths[np.argmax(vas.mean(1))]; ax[0].axvline(bd, color=INK, ls="--", lw=1); ax[0].text(bd + .3, .62, "sweet spot", fontsize=10)
ax[0].text(1.2, .97, "underfit", fontproperties=fell(11)); ax[0].text(11, .97, "overfit", fontproperties=fell(11))
ax[0].set(xlabel="max_depth (model complexity)", ylabel="accuracy", title="Validation curve", ylim=(.55, 1.04)); ax[0].legend(loc="lower right")
ax[1].plot(sizes, ltr.mean(1), "o-", color=BLUE, ms=4, label="training score"); ax[1].plot(sizes, lva.mean(1), "s-", color=SANG, ms=4, label="validation score")
ax[1].set(xlabel="number of training examples", ylabel="accuracy", title="Learning curve", ylim=(.55, 1.04)); ax[1].legend(loc="lower right")
fig.tight_layout(); save(fig, "c13_curves")

# ===== Ch14: wisdom of crowds =====
from math import comb
fig, ax = plt.subplots(figsize=(5.8, 3.3))
for p_, c in [(.55, BLUE), (.6, SANG), (.7, OCHRE)]:
    ns = np.arange(1, 102, 2); acc = [sum(comb(n, k) * p_ ** k * (1 - p_) ** (n - k) for k in range(n // 2 + 1, n + 1)) for n in ns]
    ax.plot(ns, acc, color=c, label=f"each voter right {int(p_*100)}% of the time")
ax.set(xlabel="number of independent voters (models)", ylabel="majority vote accuracy", title="The wisdom of crowds", ylim=(.5, 1.01)); ax.legend(fontsize=8.5, loc="lower right")
save(fig, "c14_crowd")

# ===== Ch14: tree vs forest =====
Xm, ym = make_moons(300, noise=.3, random_state=4)
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
regions(ax[0], DecisionTreeClassifier(random_state=0).fit(Xm, ym), Xm); pts(ax[0], Xm, ym, 10); ax[0].set(title="One deep tree: blocky and jumpy", xticks=[], yticks=[])
regions(ax[1], RandomForestClassifier(300, min_samples_leaf=3, random_state=0).fit(Xm, ym), Xm); pts(ax[1], Xm, ym, 10); ax[1].set(title="Random forest of 300 trees: smoother", xticks=[], yticks=[])
for a_ in ax: a_.grid(False)
fig.tight_layout(); save(fig, "c14_forest")

# ===== Ch15: AdaBoost rounds =====
Xa, ya = make_moons(60, noise=.25, random_state=2); ya_pm = np.where(ya == 1, 1, -1)
w = np.ones(60) / 60
fig, ax = plt.subplots(1, 4, figsize=(12, 3.1)); models, alphas = [], []
for r in range(3):
    st = DecisionTreeClassifier(max_depth=1).fit(Xa, ya, sample_weight=w); pr = np.where(st.predict(Xa) == 1, 1, -1)
    err = w[pr != ya_pm].sum(); al = .5 * np.log((1 - err) / err); models.append(st); alphas.append(al)
    regions(ax[r], st, Xa); pts(ax[r], Xa, ya, sizes=w * 60 * 25)
    ax[r].set(title=f"Round {r+1}: error {err:.2f}, say α = {al:.2f}", xticks=[], yticks=[]); ax[r].title.set_fontsize(10); ax[r].grid(False)
    w = w * np.exp(-al * ya_pm * pr); w /= w.sum()
ada = AdaBoostClassifier(n_estimators=50, random_state=0).fit(Xa, ya)
regions(ax[3], ada, Xa); pts(ax[3], Xa, ya, 14); ax[3].set(title="After 50 rounds: combined vote", xticks=[], yticks=[]); ax[3].grid(False); ax[3].title.set_fontsize(10)
fig.tight_layout(); save(fig, "c15_rounds")

# ===== Ch15: alpha vs error =====
e = np.linspace(.01, .99, 300)
fig, ax = plt.subplots(figsize=(5.6, 3.2))
ax.plot(e, .5 * np.log((1 - e) / e), color=SANG); ax.axhline(0, color=FAINT); ax.axvline(.5, color=FAINT, ls="--")
ax.text(.04, 1.6, "accurate stump:\nbig say", fontsize=10); ax.text(.52, .4, "coin-flip stump (50%):\nno say", fontsize=10); ax.text(.7, -1.6, "worse than chance:\nnegative say (flip it!)", fontsize=10)
ax.set(xlabel="weighted error ε of the weak learner", ylabel=r"its say $\alpha$", title=r"$\alpha = \frac{1}{2}\ln\frac{1-\varepsilon}{\varepsilon}$", ylim=(-2.4, 2.4))
save(fig, "c15_alpha")

# ===== Ch16: gradient boosting fits residuals =====
xg = np.sort(rng.uniform(0, 6, 80)); yg = np.sin(xg) * 2 + xg * .3 + rng.normal(0, .3, 80)
F = np.full(80, yg.mean()); preds = {0: F.copy()}; trees = []
for m in range(1, 51):
    t = DecisionTreeRegressor(max_depth=2).fit(xg[:, None], yg - F); trees.append(t); F = F + .3 * t.predict(xg[:, None]); preds[m] = F.copy()
fig, ax = plt.subplots(1, 4, figsize=(12, 3.1), sharey=True)
for a_, m in zip(ax, [0, 1, 5, 50]):
    a_.scatter(xg, yg, s=10, color=BLUE); a_.plot(xg, preds[m], color=SANG, lw=2)
    a_.set(title=f"after {m} tree{'s' if m != 1 else ''}" if m else "start: predict the average", xticks=[])
    if m in (1, 5):
        res = yg - preds[m - 1 if m == 1 else 4]
fig.tight_layout(); save(fig, "c16_steps")

# residual illustration
fig, ax = plt.subplots(1, 2, figsize=(10, 3.1))
ax[0].scatter(xg, yg, s=10, color=BLUE); ax[0].plot(xg, preds[1], color=SANG)
for a, b, c in zip(xg[::3], yg[::3], preds[1][::3]): ax[0].plot([a, a], [b, c], color=OCHRE, lw=1)
ax[0].set(title="Current model and its errors (residuals)", xticks=[])
r1 = yg - preds[1]; t2 = DecisionTreeRegressor(max_depth=2).fit(xg[:, None], r1)
ax[1].scatter(xg, r1, s=10, color=OCHRE); ax[1].plot(xg, t2.predict(xg[:, None]), color=INK, lw=2, drawstyle="steps-mid")
ax[1].axhline(0, color=FAINT); ax[1].set(title="Next tree is trained to predict those residuals", xticks=[])
fig.tight_layout(); save(fig, "c16_resid")

# ===== Ch17: second-order approximation =====
pp = np.linspace(-4, 4, 300); yv = 1
L = np.log(1 + np.exp(-pp)); p0 = -1.0
s0 = 1 / (1 + np.exp(-p0)); gr = s0 - 1; he = s0 * (1 - s0); L0 = np.log(1 + np.exp(-p0))
fig, ax = plt.subplots(figsize=(6, 3.3))
ax.plot(pp, L, color=INK, label="true loss (log-loss, y = 1)")
ax.plot(pp, L0 + gr * (pp - p0), color=BLUE, ls="--", label="1st order: slope only (gradient)")
ax.plot(pp, L0 + gr * (pp - p0) + .5 * he * (pp - p0) ** 2, color=SANG, label="2nd order: slope + curvature (XGBoost)")
ax.scatter([p0], [L0], color=INK, zorder=5); ax.scatter([p0 - gr / he], [L0 - gr * gr / (2 * he)], marker="*", s=180, color=OCHRE, zorder=5)
ax.text(p0 - gr / he - .2, L0 - gr * gr / (2 * he) - .45, r"best step $= -g/h$", fontsize=10, ha="right")
ax.set(ylim=(-.6, 4.2), xlabel="current prediction (log-odds)", ylabel="loss", title="XGBoost uses the curvature too"); ax.legend(fontsize=8.5)
save(fig, "c17_taylor")
print("part4 figs done")
