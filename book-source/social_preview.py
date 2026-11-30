"""GitHub social-preview banner (1280x640) in the style of the covers."""
src = open("covers.py").read()
helpers = src.split("# ================================================================= FRONT")[0]
helpers = helpers.replace("h, w = 1754, 1240", "h, w = 1280, 2560")
exec(helpers)
W, H = 1280, 640
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

fig = plt.figure(figsize=(6.4, 3.2), dpi=200)
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
ax.imshow(parchment(41), extent=[0, W, 0, H], zorder=0, aspect="auto")
wash(ax, 320, 320, 300, 280, (140, 95, 50), .22, 5)
wash(ax, 1000, 520, 300, 140, (60, 95, 140), .07, 6)

# frame (simpler than the cover's chain border, sized for a banner)
for m, lw in [(14, 1.3), (24, .7)]:
    for p, q in [((m, m), (W - m, m)), ((W - m, m), (W - m, H - m)), ((W - m, H - m), (m, H - m)), ((m, H - m), (m, m))]:
        seg(ax, p, q, lw=lw, c=INK2, jit=.4)
for cx_, cy_ in [(19, 19), (W - 19, 19), (19, H - 19), (W - 19, H - 19)]:
    ax.add_patch(Circle((cx_, cy_), 13, fc="#e4cc98", ec="none", zorder=2.8)); rosette(ax, cx_, cy_, 4.2)

# medallion lifted from the front cover, with a soft circular edge
cov = Image.open("figs/cover_front.jpg"); px = cov.size[0] / 1000
cx_p, cy_p, r_p = 500 * px, (1414 - 690) * px, 305 * px
crop = cov.crop((int(cx_p - r_p), int(cy_p - r_p), int(cx_p + r_p), int(cy_p + r_p))).convert("RGBA")
mask = Image.new("L", crop.size, 0); d = ImageDraw.Draw(mask)
d.ellipse((6, 6, crop.size[0] - 6, crop.size[1] - 6), fill=255); mask = mask.filter(ImageFilter.GaussianBlur(5))
crop.putalpha(mask)
R = 268; mx, my = 318, 322
ax.imshow(np.asarray(crop), extent=[mx - R, mx + R, my - R, my + R], zorder=3, interpolation="lanczos")

# title block
tx = 918
text(ax, tx, 548, "THE  CODEX  OF", 15, CINZ, c=INK2)
gilded(ax, tx, 470, "Machine", 38, DECO)
gilded(ax, tx, 385, "Learning", 38, DECO)
seg(ax, (tx - 220, 333), (tx - 25, 333), lw=.9, c=SANG); seg(ax, (tx + 25, 333), (tx + 220, 333), lw=.9, c=SANG)
rosette(ax, tx, 333, 4.5)
text(ax, tx, 298, "Theory, mathematics & practice of sixteen classic models", 10.5, FELL, c=INK2)
text(ax, tx, 238, "16 models  ·  16 hands-on Python projects  ·  every formula explained", 7.9, FELLSC, c=SANG)
text(ax, tx, 150, "MAHIR  ABSAR  KHAN", 15.5, CINZ, c=INK)
seg(ax, (tx - 200, 112), (tx + 200, 112), lw=.6, c=INK2)
text(ax, tx, 86, "Free to read on GitHub  ·  PDF, code & full book source", 8.4, FELL, c=INK2)
mirror(ax, 1240, 600, "impara dall'errore e correggi il passo", size=7.5, alpha=.45)

fig.savefig("/tmp/social.png", dpi=200)
im = Image.open("/tmp/social.png").convert("RGB")
assert im.size == (1280, 640), im.size
im.save("figs/social_preview.png", optimize=True)
print(im.size)
