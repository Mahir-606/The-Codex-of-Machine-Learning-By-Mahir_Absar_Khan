"""Book covers v2 — a Renaissance codex: knot border, gilded title, golden-spiral medallion,
Vitruvian network, anatomical neuron study, mirror writing, and an Imola-style 'map of the cost'."""
import numpy as np, glob, os, textwrap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib import font_manager as fm
from matplotlib.textpath import TextPath
from matplotlib.patches import PathPatch, Circle, Arc, Rectangle
from matplotlib.transforms import Affine2D
from scipy.ndimage import gaussian_filter
from PIL import Image

for f in glob.glob(os.path.expanduser("~/.fonts/*.ttf")):
    fm.fontManager.addfont(f)
FELL = fm.FontProperties(family="IM FELL English", style="italic")
FELLR = fm.FontProperties(family="IM FELL English")
FELLSC = fm.FontProperties(family="IM FELL English SC")
DECO = fm.FontProperties(fname=os.path.expanduser("~/.fonts/CinzelDecorative-Black.ttf"))
CINZ = fm.FontProperties(fname=os.path.expanduser("~/.fonts/Cinzel-Variable.ttf"))
INK = "#33210f"; INK2 = "#5a3d22"; SANG = "#9e3a22"; FADED = "#7d5f3c"; GOLD = "#b8862b"; GOLD2 = "#e2bd62"; LAPIS = "#2f5a8a"
W, H = 1000, 1414
rng = np.random.default_rng(1519)

# ---------------------------------------------------------------- helpers
def parchment(seed):
    r = np.random.default_rng(seed); h, w = 1754, 1240
    base = np.array([231, 208, 162], float) / 255
    n = sum(gaussian_filter(r.normal(0, 1, (h, w)), s) * a for s, a in [(1, .016), (4, .022), (22, .05), (90, .08)])
    img = base[None, None, :] * (1 + n[..., None])
    blot = gaussian_filter(r.normal(0, 1, (h, w)), 70); blot = (blot - blot.min()) / (blot.max() - blot.min())
    img *= (1 - (np.clip(blot - .6, 0, 1) * .4)[..., None] * np.array([.5, .8, 1.3]))
    for _ in range(110):
        cy, cx, rad = r.uniform(20, h - 20), r.uniform(20, w - 20), r.uniform(1.2, 5)
        y0, x0 = int(cy) - 20, int(cx) - 20; yy, xx = np.mgrid[y0:y0 + 40, x0:x0 + 40]
        d = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2) / rad
        img[y0:y0 + 40, x0:x0 + 40] *= (1 - (np.exp(-d ** 2) * r.uniform(.05, .2))[..., None] * np.array([.5, .8, 1.2]))
    img *= (1 + gaussian_filter(r.normal(0, 1, (h, w)), (0.6, 16))[..., None] * .03)
    yy, xx = np.mgrid[:h, :w]; v = ((xx / w - .5) ** 2 * 1.25 + (yy / h - .5) ** 2) ** .5
    img *= (1 - np.clip(v - .25, 0, 1)[..., None] * np.array([.7, .85, 1.1]))
    return np.clip(img, 0, 1)

def ink(ax, x, y, lw=1.2, c=INK, passes=2, jit=1.0, alpha=.88, z=3):
    x, y = np.asarray(x, float), np.asarray(y, float)
    for _ in range(passes):
        if len(x) > 4:
            wx, wy = gaussian_filter(rng.normal(0, jit, len(x)), 2), gaussian_filter(rng.normal(0, jit, len(x)), 2)
        else:
            wx, wy = rng.normal(0, jit * .4, len(x)), rng.normal(0, jit * .4, len(x))
        ax.plot(x + wx, y + wy, color=c, lw=lw * rng.uniform(.7, 1.1), alpha=alpha * rng.uniform(.65, 1), solid_capstyle="round", zorder=z)

def seg(ax, p, q, **k):
    n = max(6, int(np.hypot(q[0] - p[0], q[1] - p[1]) / 6))
    ink(ax, np.linspace(p[0], q[0], n), np.linspace(p[1], q[1], n), **k)

def circ(ax, cx, cy, r, a0=0, a1=2 * np.pi, **k):
    t = np.linspace(a0, a1 * (rng.uniform(1.0, 1.03) if a1 >= 6.28 else 1), max(40, int(r * 1.6)))
    ink(ax, cx + r * np.cos(t), cy + r * np.sin(t), **k)

def hatch(ax, cx, cy, r, ang=-50, sp=2.2, c=INK2, lw=.5, alpha=.8, z=4.5):
    a = np.deg2rad(ang); dx, dy = np.cos(a), np.sin(a)
    for o in np.arange(-r, r, sp):
        h = np.sqrt(max(r * r - o * o, 0))
        if h < 1: continue
        px, py = -dy * o, dx * o
        ax.plot([cx + px - dx * h * .9, cx + px + dx * h * .9], [cy + py - dy * h * .9, cy + py + dy * h * .9], color=c, lw=lw, alpha=alpha, zorder=z)

def mirror(ax, x, y, s, size=13, rot=0, c=FADED, alpha=.6, prop=FELL):
    tp = TextPath((0, 0), s, size=size, prop=prop)
    tr = Affine2D().scale(-1, 1).rotate_deg(rot).translate(x, y) + ax.transData
    ax.add_patch(PathPatch(tp, transform=tr, color=c, alpha=alpha, lw=0, zorder=2))

def text(ax, x, y, s, size, prop, c=INK, ha="center", alpha=1, **k):
    return ax.text(x, y, s, fontproperties=prop, fontsize=size, color=c, ha=ha, va="center", alpha=alpha, zorder=7, **k)

def gilded(ax, x, y, s, size, prop):
    t = ax.text(x, y, s, fontproperties=prop, fontsize=size, color=GOLD, ha="center", va="center", zorder=8)
    t.set_path_effects([pe.withSimplePatchShadow(offset=(1.6, -1.6), shadow_rgbFace=INK, alpha=.35),
                        pe.Stroke(linewidth=2.6, foreground=INK), pe.Normal()])
    hl = ax.text(x - .8, y + .8, s, fontproperties=prop, fontsize=size, color=GOLD2, ha="center", va="center", zorder=8.5, alpha=.45)
    hl.set_path_effects([pe.Normal()])

def curved_text(ax, cx, cy, r, s, size, start_deg, prop=FELLSC, c=SANG, alpha=.9, track=1.2):
    """Write text clockwise along a circle starting at start_deg (0 = east, 90 = north)."""
    ang = np.deg2rad(start_deg); end = ang - 2 * np.pi + .04
    wid = lambda ch: size * .3 * 1.68 if ch == " " else TextPath((0, 0), ch, size=size, prop=prop).get_extents().width * 1.68
    unit = s; k = 1
    while sum(map(wid, unit * (k + 1))) + track * len(unit) * (k + 1) <= 2 * np.pi * r * .99: k += 1
    s = unit * k; track = (2 * np.pi * r * .99 - sum(map(wid, s))) / len(s)
    for ch in s:
        w = size * .3 * 1.68 if ch == " " else TextPath((0, 0), ch, size=size, prop=prop).get_extents().width * 1.68
        if ang - (w + track) / r < end: break
        ang -= (w / 2) / r
        x, y = cx + r * np.cos(ang), cy + r * np.sin(ang)
        if ch != " ":
            ax.text(x, y, ch, fontproperties=prop, fontsize=size, color=c, alpha=alpha, ha="center", va="center",
                    rotation=np.rad2deg(ang) - 90, rotation_mode="anchor", zorder=6)
        ang -= (w / 2 + track) / r

def wash(ax, cx, cy, sx, sy, rgb, strength, seed=0):
    yy, xx = np.mgrid[0:H:2, 0:W:2]
    g = np.exp(-(((xx - cx) / sx) ** 2 + ((yy - cy) / sy) ** 2) ** 1.5)
    g *= 1 + gaussian_filter(np.random.default_rng(seed).normal(0, 1, g.shape), 10) * 3.5
    rgba = np.zeros(g.shape + (4,)); rgba[..., :3] = np.array(rgb) / 255; rgba[..., 3] = np.clip(g * strength, 0, strength * 1.3)
    ax.imshow(rgba, extent=[0, W, 0, H], origin="lower", zorder=1, aspect="auto")

def gear(ax, cx, cy, r, teeth=12, c=INK, lw=1.0, ph=0):
    t = np.linspace(0, 2 * np.pi, teeth * 40)
    rr = r + r * .13 * (np.sign(np.sin(teeth * t + ph)) + 1) / 2
    ink(ax, cx + rr * np.cos(t), cy + rr * np.sin(t), lw=lw, c=c, jit=.35)
    circ(ax, cx, cy, r * .35, lw=lw * .8, c=c); ax.add_patch(Circle((cx, cy), r * .1, fc=SANG, ec=INK, lw=.6, zorder=4, alpha=.8))
    for a in np.linspace(0, 2 * np.pi, 6, endpoint=False):
        seg(ax, (cx + r * .35 * np.cos(a), cy + r * .35 * np.sin(a)), (cx + r * .86 * np.cos(a), cy + r * .86 * np.sin(a)), lw=lw * .7, c=c, jit=.3)

def tree_sketch(ax, x, y, ang, length, depth):
    if depth == 0:
        ax.add_patch(Circle((x, y), 5, fc=SANG if rng.random() < .5 else GOLD, ec=INK, lw=.6, alpha=.75, zorder=4)); return
    x2, y2 = x + length * np.cos(np.deg2rad(ang)), y + length * np.sin(np.deg2rad(ang))
    seg(ax, (x, y), (x2, y2), lw=.5 + depth * .5, jit=.5)
    sp = 23 + rng.uniform(-5, 5)
    tree_sketch(ax, x2, y2, ang + sp, length * .73, depth - 1); tree_sketch(ax, x2, y2, ang - sp, length * .73, depth - 1)

def rosette(ax, cx, cy, r, c=SANG):
    circ(ax, cx, cy, r, lw=.9, c=c, passes=1)
    for a in np.linspace(0, 2 * np.pi, 6, endpoint=False):
        circ(ax, cx + r * np.cos(a), cy + r * np.sin(a), r, lw=.6, c=c, passes=1, alpha=.7)
    circ(ax, cx, cy, 2 * r, lw=1.1, c=c, passes=1)
    ax.add_patch(Circle((cx, cy), r * .35, fc=GOLD, ec=INK, lw=.5, zorder=5))

def border(ax):
    for m, lw in [(24, 1.7), (44, 1.0)]:
        for p, q in [((m, m), (W - m, m)), ((W - m, m), (W - m, H - m)), ((W - m, H - m), (m, H - m)), ((m, H - m), (m, m))]:
            seg(ax, p, q, lw=lw, c=INK2, jit=.5)
    # chain of interlaced links between the two frames (Leonardo's knot border)
    mid = 34; step = 17
    for x in np.arange(80, W - 79, step):
        for y in (mid, H - mid):
            ax.add_patch(Arc((x, y), 18, 13, lw=.75, color=INK2 if (x // step) % 2 else SANG, alpha=.8, zorder=3))
    for y in np.arange(80, H - 79, step):
        for x in (mid, W - mid):
            ax.add_patch(Arc((x, y), 13, 18, lw=.75, color=INK2 if (y // step) % 2 else SANG, alpha=.8, zorder=3))
    for cx, cy in [(mid, mid), (W - mid, mid), (mid, H - mid), (W - mid, H - mid)]:
        ax.add_patch(Circle((cx, cy), 23, fc="#e4cc98", ec="none", zorder=2.8)); rosette(ax, cx, cy, 7.5)

def canvas(seed):
    fig = plt.figure(figsize=(8.27, 11.69), dpi=300)
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
    ax.imshow(parchment(seed), extent=[0, W, 0, H], zorder=0, aspect="auto")
    return fig, ax

def save(fig, name):
    fig.savefig(f"/tmp/{name}.png", dpi=300); plt.close(fig)
    Image.open(f"/tmp/{name}.png").convert("RGB").save(f"figs/{name}.jpg", quality=90, optimize=True)

def dendrite(ax, x, y, ang, L, d):
    if d == 0: return
    x2, y2 = x + L * np.cos(np.deg2rad(ang)), y + L * np.sin(np.deg2rad(ang))
    seg(ax, (x, y), (x2, y2), lw=.3 + d * .33, jit=.45, passes=1)
    for da in (-27, 25): dendrite(ax, x2, y2, ang + da + rng.uniform(-8, 8), L * .68, d - 1)

# ================================================================= FRONT
fig, ax = canvas(23)
wash(ax, 500, 690, 380, 360, (140, 95, 50), .26, 1)
wash(ax, 150, 1250, 260, 200, (60, 95, 140), .10, 2)
wash(ax, 880, 260, 220, 180, (160, 60, 35), .08, 3)
border(ax)

# --- title ---
text(ax, 500, 1318, "THE  CODEX  OF", 23, CINZ, c=INK2)
gilded(ax, 500, 1235, "Machine", 62, DECO)
gilded(ax, 500, 1140, "Learning", 62, DECO)
seg(ax, (240, 1083), (440, 1083), lw=1, c=SANG); seg(ax, (560, 1083), (760, 1083), lw=1, c=SANG)
rosette(ax, 500, 1083, 6)
text(ax, 500, 1050, "Theory, mathematics & practice of sixteen classic models", 15.5, FELL, c=INK2)

# --- medallion ---
cx, cy, R = 500, 690, 262
ax.add_patch(Circle((cx, cy), R + 34, fc="#e9d3a2", ec="none", alpha=.55, zorder=1.5))
circ(ax, cx, cy, R + 34, lw=1.6, passes=3); circ(ax, cx, cy, R + 4, lw=1.2, passes=2)
for k in range(72):
    a = 2 * np.pi * k / 72; r0, r1 = (R + 4, R + 10) if k % 6 else (R + 4, R + 16)
    seg(ax, (cx + r0 * np.cos(a), cy + r0 * np.sin(a)), (cx + r1 * np.cos(a), cy + r1 * np.sin(a)), lw=.6, c=INK2, passes=1, jit=.2)
curved_text(ax, cx, cy, R + 19, "IMPARARE DAGLI ESEMPI · CORREGGERE L'ERRORE · GENERALIZZARE · ", 9.5, 175, track=1.6)
# golden rectangle and spiral (red chalk & gold)
gw = 2 * R * .86; gh = gw / 1.618; x0, y0 = cx - gw / 2, cy - gh / 2
x, y, w_, h_ = x0, y0, gw, gh; d = 0
centres = []
for i in range(9):
    if d == 0:   s = h_; sq = (x, y, s); arc_c, a0 = (x + s, y), 90; x += s; w_ -= s
    elif d == 1: s = w_; sq = (x, y + h_ - s, s); arc_c, a0 = (x, y + h_ - s), 0; h_ -= s
    elif d == 2: s = h_; sq = (x + w_ - s, y, s); arc_c, a0 = (x + w_ - s, y + s), 270; w_ -= s
    else:        s = w_; sq = (x, y, s); arc_c, a0 = (x + s, y + s), 180; y += s; h_ -= s
    ax.add_patch(Rectangle(sq[:2], sq[2], sq[2], fill=False, ec=SANG, lw=.5, alpha=.35, zorder=2))
    ax.add_patch(Arc(arc_c, 2 * s, 2 * s, theta1=a0, theta2=a0 + 90, ec=GOLD, lw=1.6, alpha=.8, zorder=2.5))
    d = (d + 1) % 4
# Vitruvian circle + square + network
r2 = 205
circ(ax, cx, cy, r2, lw=1.4, passes=3)
sq = 2 * r2 * .86; bx, by = cx - sq / 2, cy - r2
for p, q in [((bx, by), (bx + sq, by)), ((bx + sq, by), (bx + sq, by + sq)), ((bx + sq, by + sq), (bx, by + sq)), ((bx, by + sq), (bx, by))]:
    seg(ax, p, q, lw=1.3, passes=3)
for p, q in [((bx, by), (bx + sq, by + sq)), ((bx + sq, by), (bx, by + sq))]:
    seg(ax, p, q, lw=.5, c=SANG, alpha=.4, jit=.4)
layers = [3, 4, 4, 2]; xs = np.linspace(cx - 125, cx + 125, 4); nodes = []
for xl, n in zip(xs, layers):
    nodes.append([(xl, yv) for yv in np.linspace(cy - 30 * (n - 1), cy + 30 * (n - 1), n)])
for A, B in zip(nodes[:-1], nodes[1:]):
    for p in A:
        for q in B: seg(ax, p, q, lw=.45, c=INK2, passes=1, alpha=.6, jit=.3)
for L, layer in enumerate(nodes):
    for (xn, yn) in layer:
        rn = 11.5
        ax.add_patch(Circle((xn, yn), rn, fc="#efdcae", ec="none", zorder=4))
        hatch(ax, xn + 2.5, yn - 2.5, rn * .78, sp=1.9)
        if L == len(nodes) - 1: ax.add_patch(Circle((xn - 3, yn + 3), 3.5, fc=SANG, ec="none", alpha=.8, zorder=5))
        circ(ax, xn, yn, rn, lw=1.05, c=SANG if L == len(nodes) - 1 else INK)
for (xn, yn) in nodes[0]: seg(ax, (xn - 55, yn), (xn - 15, yn), lw=.9, c=INK2)
for (xn, yn) in nodes[-1]: seg(ax, (xn + 15, yn), (xn + 55, yn), lw=.9, c=SANG)
text(ax, xs[0] - 40, cy - 108, "x", 14, FELL, c=INK2); text(ax, xs[-1] + 42, cy - 70, "ŷ", 14, FELL, c=SANG)
# shadow hatching (left-handed) under the medallion
for a in np.linspace(np.deg2rad(-150), np.deg2rad(-20), 90):
    r0 = R + 38; L_ = 10 + 20 * np.sin((a + np.deg2rad(150)) / np.deg2rad(130) * np.pi)
    p0 = (cx + r0 * np.cos(a), cy + r0 * np.sin(a)); seg(ax, p0, (p0[0] + L_ * .55, p0[1] - L_ * .8), lw=.45, c=INK2, passes=1, alpha=.5, jit=.15)

# --- margin studies ---
# anatomical neuron (left)
nx_, ny_ = 115, 925
for a in (70, 115, 160, 30, 200): dendrite(ax, nx_, ny_, a + rng.uniform(-10, 10), 26, 3)
ax.add_patch(Circle((nx_, ny_), 13, fc="#dcbf8c", ec="none", zorder=4)); hatch(ax, nx_ + 3, ny_ - 3, 11, sp=1.6)
circ(ax, nx_, ny_, 13, lw=1.1); ax.add_patch(Circle((nx_ - 3, ny_ + 3), 3.5, fc=SANG, ec="none", alpha=.75, zorder=5))
ay = np.linspace(ny_ - 13, ny_ - 190, 70); axx = nx_ + 10 * np.sin((ay - ny_) / 20)
ink(ax, axx, ay, lw=1.2)
for k in range(8, 64, 10): circ(ax, axx[k], ay[k], 4, lw=.55, c=INK2, passes=1)
for da in (-55, -90, -125): dendrite(ax, axx[-1], ay[-1], da, 14, 2)
mirror(ax, 175, 990, "neurone", size=14, alpha=.7, c=INK2)
# sigmoid & clusters (right)
sx, sy = 880, 930
zz = np.linspace(-6, 6, 80); ink(ax, sx + zz * 8.5, sy + 46 / (1 + np.exp(-zz)) - 23, lw=1.4, c=SANG)
seg(ax, (sx - 58, sy - 23), (sx + 58, sy - 23), lw=.6, c=INK2); seg(ax, (sx, sy - 34), (sx, sy + 34), lw=.6, c=INK2)
text(ax, sx, sy + 46, "sigmoide", 11.5, FELL, c=INK2)
for (mx, my), col in zip([(860, 790), (905, 735), (845, 705)], [INK, SANG, LAPIS]):
    for q in rng.normal([mx, my], 10, (11, 2)): ax.add_patch(Circle(q, 2.3, fc=col, ec="none", alpha=.85, zorder=4))
    circ(ax, mx, my, 24, lw=.55, c=col, passes=1, alpha=.65)
text(ax, 875, 665, "k-medie", 11.5, FELL, c=INK2)
# bottom studies: decision tree, regression, gears
tree_sketch(ax, 175, 255, 90, 44, 5)
seg(ax, (120, 255), (230, 255), lw=1, c=INK2)
for k in range(11): seg(ax, (125 + k * 10, 252), (118 + k * 10, 239), lw=.45, c=INK2, passes=1, alpha=.6)
px = np.linspace(380, 620, 14); py = 300 + (px - 380) * .12 + rng.normal(0, 6, 14)
for a_, b_ in zip(px, py): ax.add_patch(Circle((a_, b_), 2.6, fc=INK, ec="none", zorder=4, alpha=.85))
seg(ax, (370, 299), (630, 330), lw=1.1, c=SANG)
gear(ax, 820, 300, 36, 14); gear(ax, 868, 258, 23, 10, ph=.3); gear(ax, 786, 252, 17, 8, ph=.2)
for s, (x_, y_, r_) in zip(["la discesa del gradiente trova il fondo della valle", "molti deboli insieme fanno un forte",
                            "la foresta vota, ogni albero sbaglia diversamente"], [(640, 395, -2), (410, 228, 1), (960, 990, 0)]):
    mirror(ax, x_, y_, s, size=12.5, rot=r_, alpha=.55)

# --- author ---
seg(ax, (210, 172), (790, 172), lw=.8, c=INK2)
text(ax, 500, 138, "MAHIR  ABSAR  KHAN", 25, CINZ, c=INK)
rosette(ax, 255, 138, 5); rosette(ax, 745, 138, 5)
text(ax, 500, 98, "Sixteen models · explained simply · drawn generously · coded line by line", 12.5, FELL, c=SANG)
save(fig, "cover_front")

# ================================================================= BACK
fig, ax = canvas(31)
wash(ax, 500, 850, 330, 300, (140, 95, 50), .22, 4)
border(ax)
text(ax, 500, 1330, "Learn as Leonardo learned:", 22, FELL, c=INK)
text(ax, 500, 1292, "look closely, sketch it, ask why.", 22, FELL, c=SANG)
blurb = ("Machine learning can feel like a locked room full of Greek letters. This codex opens the door. "
         "Each model begins with a picture from everyday life, then builds the mathematics one small step at a time, "
         "with worked examples you can check with a pencil, and sixteen complete projects explained line by line.")
for i, line in enumerate(textwrap.wrap(blurb, 84)):
    text(ax, 500, 1240 - i * 27, line, 13.5, FELLR, c=INK)

# --- Mappa del Costo: an Imola-style circular map of a cost landscape ---
mx_, my_, MR = 500, 885, 172
ax.add_patch(Circle((mx_, my_), MR + 22, fc="#ead6a8", ec="none", alpha=.6, zorder=1.5))
g = np.linspace(-1, 1, 400); GX, GY = np.meshgrid(g, g)
F = lambda x, y: 1 - .9 * np.exp(-((x - .28) ** 2 + (y + .22) ** 2) / .10) - .55 * np.exp(-((x + .45) ** 2 + (y - .38) ** 2) / .05) + .3 * (x ** 2 + y ** 2) + .04 * np.sin(6 * x) * np.cos(5 * y)
Z = F(GX, GY)
ext = [mx_ - MR, mx_ + MR, my_ - MR, my_ + MR]
clip = Circle((mx_, my_), MR, transform=ax.transData)
from matplotlib.colors import LinearSegmentedColormap
sep = LinearSegmentedColormap.from_list("sep", ["#6b4423", "#c9a46a", "#f1e2bb"])
cf = ax.contourf(GX * MR + mx_, GY * MR + my_, Z, levels=14, cmap=sep, alpha=.42, zorder=2)
cf.set_clip_path(clip)
cs = ax.contour(GX * MR + mx_, GY * MR + my_, Z, levels=20, colors=INK2, linewidths=.6, alpha=.85, zorder=2.5)
cs.set_clip_path(clip)
for k in range(16):  # wind lines
    a = 2 * np.pi * k / 16; seg(ax, (mx_, my_), (mx_ + MR * np.cos(a), my_ + MR * np.sin(a)), lw=.4, c=SANG, alpha=.45, passes=1, jit=.2)
circ(ax, mx_, my_, MR, lw=1.5, passes=3); circ(ax, mx_, my_, MR + 22, lw=1.2, passes=2)
for k in range(64):
    a = 2 * np.pi * k / 64; seg(ax, (mx_ + MR * np.cos(a), my_ + MR * np.sin(a)), (mx_ + (MR + (9 if k % 4 else 15)) * np.cos(a), my_ + (MR + (9 if k % 4 else 15)) * np.sin(a)), lw=.5, c=INK2, passes=1, jit=.1)
winds = ["TRAMONTANA", "GRECO", "LEVANTE", "SCIROCCO", "OSTRO", "LIBECCIO", "PONENTE", "MAESTRO"]
for i, wnm in enumerate(winds):
    a = np.pi / 2 - i * np.pi / 4
    ax.text(mx_ + (MR + 36) * np.cos(a), my_ + (MR + 36) * np.sin(a), wnm, fontproperties=FELLSC, fontsize=9.5, color=SANG,
            rotation=np.rad2deg(a) - 90, ha="center", va="center", zorder=6)
# gradient descent path
p = np.array([.82, .72]); path = [p.copy()]
for _ in range(60):
    e = 1e-4; gr = np.array([(F(p[0] + e, p[1]) - F(p[0] - e, p[1])) / (2 * e), (F(p[0], p[1] + e) - F(p[0], p[1] - e)) / (2 * e)])
    p = p - .045 * gr / max(1, np.linalg.norm(gr) * .6); path.append(p.copy())
path = np.array(path) * MR + [mx_, my_]
ink(ax, path[:, 0], path[:, 1], lw=1.4, c=SANG, passes=2, jit=.3, z=5)
for q in path[::6]: ax.add_patch(Circle(q, 3.6, fc=SANG, ec=PARCH if False else "#f0dfb5", lw=.6, zorder=6))
ax.scatter(*path[-1], marker="*", s=170, color=GOLD, edgecolor=INK, lw=.7, zorder=7)
text(ax, 500, 632, "Mappa del costo — the cost landscape, with gradient descent walking downhill to the valley floor", 11.5, FELL, c=INK2)
gear(ax, 845, 1010, 30, 12); gear(ax, 888, 975, 19, 8, ph=.4)
tree_sketch(ax, 150, 940, 90, 32, 4)
mirror(ax, 230, 1060, "la natura è piena di infinite ragioni", size=12, alpha=.5)

# --- inside ---
text(ax, 500, 598, "INSIDE  THIS  CODEX", 15, CINZ, c=SANG)
left = ["Linear & Polynomial Regression", "Logistic Regression & Softmax", "k-Nearest Neighbours", "Naive Bayes",
        "Decision Trees", "Support Vector Machines", "k-Means Clustering", "DBSCAN"]
right = ["Principal Component Analysis", "Artificial Neural Networks", "Hyperparameter Tuning", "Bagging & Random Forests",
         "AdaBoost", "Gradient Boosting", "XGBoost", "Stacking"]
for i, (a_, b_) in enumerate(zip(left, right)):
    text(ax, 150, 565 - i * 22.5, "·  " + a_, 12.5, FELLR, ha="left")
    text(ax, 540, 565 - i * 22.5, "·  " + b_, 12.5, FELLR, ha="left")

# --- about the author ---
seg(ax, (130, 368), (870, 368), lw=.7, c=INK2)
text(ax, 500, 342, "ABOUT  THE  AUTHOR", 14, CINZ, c=SANG)
bio = ("Mahir Absar Khan is an industrial and production engineer and a Research Assistant at the Computational "
       "Intelligence and Operations Laboratory. He researches machine learning and LLMs in supply chains, manufacturing, "
       "and healthcare, and has co-authored papers at ACM, ICML, IJCAI, and AAAI venues.")
for i, line in enumerate(textwrap.wrap(bio, 82)):
    text(ax, 500, 310 - i * 24, line, 12.5, FELLR, c=INK)
seg(ax, (130, 210), (870, 210), lw=.7, c=INK2)
text(ax, 500, 160, "THE CODEX OF MACHINE LEARNING", 17, CINZ, c=INK)
text(ax, 500, 124, "Mahir Absar Khan", 15, FELL, c=SANG)
rosette(ax, 210, 160, 5); rosette(ax, 790, 160, 5)
save(fig, "cover_back")
print("covers v2 done")
