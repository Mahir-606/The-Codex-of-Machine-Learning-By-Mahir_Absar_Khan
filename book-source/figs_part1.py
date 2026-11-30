from figstyle import *
import numpy as np
rng = np.random.default_rng(7)

# ---------- Ch1: three kinds of learning ----------
fig, ax = plt.subplots(1, 3, figsize=(11, 3.4))
x = rng.uniform(0, 10, 40); y = 2 + 0.8 * x + rng.normal(0, 1, 40)
ax[0].scatter(x, y, s=16, color=BLUE); ax[0].plot([0, 10], [2, 10], color=SANG)
ax[0].set(title="Regression: predict a number", xlabel="hours studied", ylabel="exam score")
a = rng.normal([3, 3], 1.0, (30, 2)); b = rng.normal([7, 6.5], 1.0, (30, 2))
ax[1].scatter(*a.T, s=16, color=BLUE, marker="o", label="pass")
ax[1].scatter(*b.T, s=18, color=SANG, marker="^", label="fail")
ax[1].plot([1, 9.5], [9, 0.5], color=INK, ls="--"); ax[1].legend(loc="upper right")
ax[1].set(title="Classification: predict a category", xlabel="feature 1", ylabel="feature 2")
c = np.vstack([rng.normal(m, .7, (25, 2)) for m in [(2, 2), (7, 3), (4, 7)]])
ax[2].scatter(*c.T, s=16, color=INKSOFT)
for m, col in zip([(2, 2), (7, 3), (4, 7)], [SANG, BLUE, OCHRE]):
    ax[2].add_patch(plt.Circle(m, 1.9, fill=False, ls="--", color=col, lw=1.5))
ax[2].set(title="Clustering: find hidden groups", xlabel="feature 1", ylabel="feature 2", aspect="equal")
fig.tight_layout(); save(fig, "c1_types")

# ---------- Ch1: under / good / over fitting ----------
xs = np.sort(rng.uniform(0, 1, 18)); ys = np.sin(2 * np.pi * xs) + rng.normal(0, .25, 18)
grid = np.linspace(0, 1, 400)
fig, ax = plt.subplots(1, 3, figsize=(11, 3.2), sharey=True)
for a_, deg, t in zip(ax, [1, 3, 14], ["Underfitting (too simple)", "Good fit (just right)", "Overfitting (memorised noise)"]):
    co = np.polyfit(xs, ys, deg)
    a_.scatter(xs, ys, s=22, color=BLUE, zorder=3)
    a_.plot(grid, np.clip(np.polyval(co, grid), -2, 2), color=SANG)
    a_.set(title=t, ylim=(-2, 2), xticks=[], yticks=[])
    a_.text(0.5, -1.8, f"degree {deg} polynomial", ha="center", fontproperties=fell(11))
fig.tight_layout(); save(fig, "c1_fit")

# ---------- Ch1: bias–variance darts ----------
fig, ax = plt.subplots(1, 4, figsize=(11, 3.1))
specs = [("Low bias\nlow variance", 0, .15), ("Low bias\nhigh variance", 0, .55),
         ("High bias\nlow variance", .8, .15), ("High bias\nhigh variance", .8, .55)]
for a_, (t, bias, var) in zip(ax, specs):
    for r, col in zip([2, 1.5, 1, .5], [VELLUM, "#EADCC0", VELLUM, "#EADCC0"]):
        a_.add_patch(plt.Circle((0, 0), r, color=col, ec=INKSOFT, lw=.8))
    a_.add_patch(plt.Circle((0, 0), .18, color=SANG))
    p = rng.normal([bias, bias * .6], var, (12, 2))
    a_.scatter(*p.T, s=22, color=BLUE, zorder=3, edgecolor=PARCH, lw=.8)
    a_.set(xlim=(-2.1, 2.1), ylim=(-2.1, 2.1), aspect="equal", xticks=[], yticks=[], title=t)
    a_.grid(False); [s.set_visible(False) for s in a_.spines.values()]
fig.tight_layout(); save(fig, "c1_darts")

# ---------- Ch2: straight line ----------
fig, ax = plt.subplots(figsize=(5.2, 3.6))
xx = np.linspace(-1, 6, 10); ax.plot(xx, 0.5 * xx + 1, color=SANG)
ax.plot([2, 4], [2, 2], color=BLUE, lw=1.4); ax.plot([4, 4], [2, 3], color=BLUE, lw=1.4)
ax.text(3, 1.75, "run = 2", ha="center", color=BLUE); ax.text(4.1, 2.45, "rise = 1", color=BLUE)
ax.scatter([0], [1], color=INK, zorder=4); ax.annotate("intercept c = 1\n(where the line\ncrosses the y-axis)", (0, 1), (0.4, 2.6),
            arrowprops=dict(arrowstyle="->", color=INKSOFT), fontsize=10)
ax.text(3.6, 4.0, r"$y = 0.5\,x + 1$", fontsize=14, color=SANG)
ax.text(1.0, -0.2, "slope m = rise / run = 1/2 = 0.5", fontproperties=fell(12))
ax.axhline(0, color=INKSOFT, lw=.8); ax.axvline(0, color=INKSOFT, lw=.8)
ax.set(xlim=(-1, 6), ylim=(-0.6, 4.6), xlabel="x", ylabel="y"); save(fig, "c2_line")

# ---------- Ch2: normal curve ----------
fig, ax = plt.subplots(figsize=(6.4, 3.2))
z = np.linspace(-4, 4, 400); pdf = np.exp(-z ** 2 / 2) / np.sqrt(2 * np.pi)
ax.plot(z, pdf, color=INK)
ax.fill_between(z, pdf, where=abs(z) <= 2, color=OCHRE, alpha=.25)
ax.fill_between(z, pdf, where=abs(z) <= 1, color=SANG, alpha=.35)
ax.text(0, .17, "68%", ha="center", fontsize=13, color=INK); ax.text(1.5, .04, "95% within\n2 std", ha="center", fontsize=9)
ax.set(xticks=[-3, -2, -1, 0, 1, 2, 3], xticklabels=[r"$\mu-3\sigma$", r"$\mu-2\sigma$", r"$\mu-\sigma$", r"$\mu$", r"$\mu+\sigma$", r"$\mu+2\sigma$", r"$\mu+3\sigma$"],
       yticks=[], title="The bell curve (normal distribution)")
save(fig, "c2_normal")

# ---------- Ch2: exp and log ----------
fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
t = np.linspace(-3, 2.3, 200); ax[0].plot(t, np.exp(t), color=SANG)
ax[0].set(title=r"$y=e^x$ — always positive, grows fast", ylim=(0, 10)); ax[0].scatter([0], [1], color=INK, zorder=3)
ax[0].annotate("passes through (0, 1)", (0, 1), (-2.8, 4), arrowprops=dict(arrowstyle="->", color=INKSOFT))
t2 = np.linspace(0.02, 6, 300); ax[1].plot(t2, np.log(t2), color=BLUE)
ax[1].axhline(0, color=INKSOFT, lw=.8); ax[1].scatter([1], [0], color=INK, zorder=3)
ax[1].set(title=r"$y=\ln x$ — the undo button of $e^x$", ylim=(-4, 2.2))
ax[1].annotate("log of a tiny number\nis very negative", (0.05, -3), (1.5, -3.2), arrowprops=dict(arrowstyle="->", color=INKSOFT))
fig.tight_layout(); save(fig, "c2_explog")

# ---------- Ch2: derivative = slope of tangent ----------
fig, ax = plt.subplots(figsize=(6, 3.6))
u = np.linspace(-3, 3, 200); ax.plot(u, u ** 2, color=INK, label=r"$f(x)=x^2$")
for x0, col in [(-2, BLUE), (0, GREEN), (1.5, SANG)]:
    s = 2 * x0; uu = np.linspace(x0 - 1.1, x0 + 1.1, 10)
    ax.plot(uu, x0 ** 2 + s * (uu - x0), color=col, lw=1.6)
    ax.scatter([x0], [x0 ** 2], color=col, zorder=4)
    ax.text(x0, x0 ** 2 + 1.2, f"slope = {s:g}", color=col, ha="center", fontsize=10)
ax.set(ylim=(-1.5, 9.5), xlabel="x", ylabel="f(x)", title="The derivative is the slope of the tangent line: $f'(x)=2x$")
save(fig, "c2_tangent")

# ---------- Ch2: gradient descent valley ----------
fig, ax = plt.subplots(1, 3, figsize=(11, 3.2), sharey=True)
J = lambda w: (w - 3) ** 2 + 1
for a_, lr, t in zip(ax, [0.05, 0.3, 0.97], ["Learning rate too small:\nslow crawl", "Learning rate just right:\nquick and steady", "Learning rate too big:\nzig-zag (may explode)"]):
    ww = np.linspace(-1, 7, 200); a_.plot(ww, J(ww), color=INK)
    w = -0.5; pts = [w]
    for _ in range(8): w = w - lr * 2 * (w - 3); pts.append(w)
    pts = np.array(pts)
    a_.plot(pts, J(pts), color=SANG, lw=1, ls="--", marker="o", ms=6, mfc=SANG, mec=PARCH)
    a_.scatter([3], [1], marker="*", s=160, color=OCHRE, zorder=5)
    a_.set(title=t, xlabel="weight w", xlim=(-1, 7), ylim=(0, 18))
ax[0].set_ylabel("cost J(w)")
fig.tight_layout(); save(fig, "c2_gd")

# ---------- Ch2: distances ----------
fig, ax = plt.subplots(figsize=(4.6, 4))
ax.set(xlim=(-.5, 5.5), ylim=(-.5, 4.5), xticks=range(6), yticks=range(5), aspect="equal")
ax.plot([1, 4], [1, 3], color=SANG, lw=2.2, label="Euclidean = √(3²+2²) ≈ 3.61")
ax.plot([1, 4, 4], [1, 1, 3], color=BLUE, lw=2.2, ls="--", label="Manhattan = 3 + 2 = 5")
ax.scatter([1, 4], [1, 3], s=70, color=INK, zorder=4)
ax.text(.75, .55, "A (1,1)"); ax.text(3.6, 3.25, "B (4,3)")
ax.legend(loc="upper left", fontsize=9); ax.set_title("Two ways to measure distance")
save(fig, "c2_dist")
print("part1 figs done")
