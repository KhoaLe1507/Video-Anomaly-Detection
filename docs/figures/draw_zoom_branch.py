"""Figure of the place-guided zoom on top of run A (oneshot/zoom.py, oneshot/configs/zoom_A.yaml). Run: python docs/figures/draw_zoom_branch.py"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle

plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans", "pdf.fonttype": 42})
K, G, LG = "#424242", "#9E9E9E", "#EDEDED"
BL, BF, BM = "#1E88E5", "#E3F2FD", "#BBDEFB"
GR, GF = "#43A047", "#E8F5E9"
OR, OF = "#FB8C00", "#FFE0B2"
YE, YF = "#F9A825", "#FFFDE7"
RD = "#E53935"
W, H = 25.4, 17.6
fig, ax = plt.subplots(figsize=(W, H)); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off"); fig.subplots_adjust(0, 0, 1, 1)


def box(x, y, w, h, t="", ec=K, fc="white", fs=17, b=False, lw=3, z=3, c="black", ls="-"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.1", ec=ec, fc=fc, lw=lw, zorder=z, ls=ls))
    ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=fs, weight="bold" if b else "normal", color=c, zorder=z + 1, linespacing=1.35)


def arr(*p, c=K, lw=3, ls="-", z=2, ms=24):
    for a, b in zip(p[:-2], p[1:-1]):
        ax.plot([a[0], b[0]], [a[1], b[1]], color=c, lw=lw, ls=ls, zorder=z, solid_capstyle="round")
    ax.add_patch(FancyArrowPatch(p[-2], p[-1], arrowstyle="-|>", mutation_scale=ms, color=c, lw=lw, ls=ls, zorder=z, shrinkA=0, shrinkB=0))


def txt(x, y, s, fs=15, c=K, b=False, ha="center", va="center", **k):
    ax.text(x, y, s, fontsize=fs, color=c, weight="bold" if b else "normal", ha=ha, va=va, zorder=9, linespacing=1.35, **k)


def plus(x, y, r=0.3):
    ax.add_patch(Circle((x, y), r, ec=K, fc="white", lw=3, zorder=4))
    ax.plot([x - .17, x + .17], [y, y], color=K, lw=3, zorder=5); ax.plot([x, x], [y - .17, y + .17], color=K, lw=3, zorder=5)


def road(x, y, w, h, z=7, crops=False):
    """A small road scene: a far blue car and a red car about to cut in."""
    ax.add_patch(Polygon([(x + .15 * w, y + .05 * h), (x + .85 * w, y + .05 * h), (x + .55 * w, y + .6 * h), (x + .45 * w, y + .6 * h)], fc="#CFD8DC", ec="none", zorder=z))
    ax.plot([x + .5 * w, x + .5 * w], [y + .1 * h, y + .55 * h], color="white", lw=2.2, ls=(0, (2, 1.6)), zorder=z + 1)
    ax.add_patch(Rectangle((x + .53 * w, y + .42 * h), .06 * w, .07 * h, fc=BL, ec="none", zorder=z + 1))
    ax.add_patch(Rectangle((x + .36 * w, y + .3 * h), .1 * w, .1 * h, fc=RD, ec="none", zorder=z + 1))
    ax.plot([x + .03 * w, x + .97 * w], [y + .6 * h, y + .6 * h], color="#B0BEC5", lw=1.5, zorder=z)
    if crops:
        for cx, cy in ((.41, .35), (.56, .455)):
            ax.add_patch(Rectangle((x + (cx - .12) * w, y + cy * h - .12 * w), .24 * w, .24 * w, fc="none", ec=OR, lw=2.4, ls=(0, (3, 2)), zorder=z + 2))


def panel(x, y, w, h, t):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.12", ec=G, fc="#FDFDFD", lw=2.8, ls=(0, (6, 4)), zorder=0))
    txt(x + .4, y + h - .42, t, 18, "#212121", True, ha="left")


# ---------------------------------------------------------------- (a) pipeline
txt(.5, 17.05, "(a) Place-guided zoom: a close-up branch on the frozen run A encoder", 20, "#212121", True, ha="left")
for i in range(4):                                                           # window of 16 frames, 4 drawn
    x, y = .45 + .27 * i, 11.0 + .2 * i
    ax.add_patch(FancyBboxPatch((x, y), 2.0, 1.25, boxstyle="round,pad=0,rounding_size=0.07", ec="#BDBDBD" if i < 3 else K, fc="#FAFAFA", lw=2.6, zorder=3 + i))
road(1.26, 11.6, 2.0, 1.25, crops=True)
txt(2.2, 10.5, "16 frames, $112\\times112$\n(orange: the two crops)", 14.5)

ax.add_patch(FancyBboxPatch((3.95, 9.75), 7.9, 4.55, boxstyle="round,pad=0,rounding_size=0.12", ec=GR, fc="#F6FBF6", lw=3, zorder=1, ls=(0, (6, 3))))
txt(7.9, 13.85, "Run A: Conv–Swin encoder (14.57M, frozen)", 17.5, "#2E7D32", True)
st = [("Conv", "×2", "$56^2$, 64"), ("Conv", "×2", "$28^2$, 128"), ("Swin", "×6", "$14^2$, 256"), ("Swin", "×2", "$7^2$, 512")]
hs = [2.2, 1.85, 1.5, 1.15]
for i, ((n, r, d), h) in enumerate(zip(st, hs)):
    x = 4.25 + 1.93 * i
    box(x, 11.75 - h / 2, 1.45, h, f"{n}\n{r}", GR, "white" if i < 2 else GF, 16, True)
    txt(x + .72, 13.25, f"Stage {i + 1}\n{d}", 13)
    if i:
        arr((x - .48, 11.75), (x, 11.75), ms=20)
arr((3.35, 11.75), (4.25, 11.75))
txt(7.9, 10.05, "eval mode: no dropout, BatchNorm statistics unchanged, no gradient", 12.5, "#2E7D32")

# run A heads: place map, summary, logit
xh = 12.55
arr((11.6, 11.75), (12.0, 11.75), (12.0, 14.3), (xh, 14.3), ms=20)
arr((12.0, 11.75), (xh, 11.75), ms=20)
arr((12.0, 11.75), (12.0, 9.95), (xh, 9.95), ms=20)
heat = [[.05, .05, .1, .1, .05, .05, .05], [.05, .1, .2, .3, .1, .05, .05], [.05, .2, .5, .95, .4, .1, .05], [.05, .15, .55, .5, .3, .7, .1],
        [.05, .1, .2, .2, .15, .3, .05], [.05, .05, .05, .1, .05, .05, .05], [.05, .05, .05, .05, .05, .05, .05]]
s = .2
for i in range(7):
    for j in range(7):
        v = heat[6 - j][i]
        ax.add_patch(Rectangle((xh + i * s, 13.6 + j * s), s, s, ec="white", fc=(1, 1 - .45 * v, 1 - .95 * v), lw=1.2, zorder=3))
for i, j in ((3, 4), (5, 3)):
    ax.add_patch(Rectangle((xh + i * s, 13.6 + j * s), s, s, ec=OR, fc="none", lw=2.8, zorder=4))
txt(xh + .7, 15.3, "place map $14\\times14$\n(learned from DoTA boxes)", 13)
box(xh, 11.3, 2.0, .9, "summary $h_t$ (256)", GR, GF, 14)
box(xh, 9.55, 2.0, .8, "run A logit $s_t$", GR, GF, 14)

# zoom path
box(15.0, 13.7, 2.2, 1.2, "top-2 places\n(≥ 3 cells apart)", K, fs=14.5); arr((13.95, 14.3), (15.0, 14.3), ms=20)
box(17.75, 13.7, 2.4, 1.2, "RoIAlign crops\n40×40 px, 5 frames", K, fs=14.5); arr((17.2, 14.3), (17.75, 14.3), ms=20)
arr((1.3, 12.5), (1.3, 15.85), (18.95, 15.85), (18.95, 14.9), c=G, lw=2.6, ms=20)
txt(9.5, 16.12, "pixels of the input frames", 13, "#757575")
box(20.75, 13.55, 2.3, 1.5, "ZoomNet\n0.91M", OR, OF, 16.5, True); arr((20.15, 14.3), (20.75, 14.3), c=OR, ms=20)
box(15.0, 12.3, 2.2, .85, "(x, y), confidence", YE, YF, 13); arr((16.1, 13.7), (16.1, 13.15), c=YE, lw=2.6, ms=18)
box(17.75, 12.3, 2.4, .85, "Linear 3 → 256", K, fs=13.5); arr((17.2, 12.72), (17.75, 12.72), ms=18)
plus(21.9, 12.72)
arr((21.9, 13.55), (21.9, 13.02), c=OR, ms=18); arr((20.15, 12.72), (21.6, 12.72), ms=18)
txt(22.35, 12.72, "max over\n2 crops", 12.5, ha="left")
box(20.75, 11.3, 2.3, .9, "Fuse MLP", BL, BM, 16, True)
arr((21.9, 12.42), (21.9, 12.2), c=OR, ms=16)
txt(21.9, 11.05, "$[h_t\\,;\\,z_t]\\to\\Delta z_t$, last layer = 0", 12.5, va="top")
arr((14.55, 11.75), (20.75, 11.75), c=GR)
plus(23.85, 11.75)
arr((23.05, 11.75), (23.55, 11.75), c=BL, ms=20)
arr((14.55, 9.95), (23.85, 9.95), (23.85, 11.45), c=GR)
txt(19.0, 10.22, "$s_t$", 14, "#2E7D32")
box(23.5, 12.55, 1.6, 1.2, "score\n$p_t$", OR, OF, 15, True); arr((23.85, 12.05), (23.85, 12.55), ms=18)
txt(24.3, 14.15, "sigmoid", 12.5)
box(20.4, 16.15, 4.7, 1.1, "trained: the zoom branch only (1.04M)\n$\\mathcal{L}=\\mathrm{BCE}(s_t+\\Delta z_t)+0.5\\,\\mathrm{rank}$", YE, YF, 13)
for yy, f, e, t in ((9.3, GF, GR, "frozen (run A)"), (8.8, OF, OR, "trained (new)")):
    ax.add_patch(Rectangle((xh, yy - .15), .5, .32, fc=f, ec=e, lw=2.4, zorder=4)); txt(xh + .65, yy, t, 13.5, ha="left")
txt(15.0, 9.05, "At the start $\\Delta z_t=0$: the model is exactly run A. Online: step $k$ sees frames $\\leq 2k+1$ only.", 13.5, "#757575", ha="left")

# ---------------------------------------------------------------- (b) ZoomNet
panel(.45, 3.55, 24.5, 4.85, "(b) ZoomNet: one crop of one step (stride 1 first, so a ~9 px vehicle keeps ~9×9 positions)")
yc = 6.05
for i in range(4):                                                           # the crop over 4 frames
    x, y = .8 + .2 * i, yc - .75 + .15 * i
    ax.add_patch(FancyBboxPatch((x, y), 1.1, 1.1, boxstyle="round,pad=0,rounding_size=0.05", ec="#BDBDBD" if i < 3 else OR, fc="#FAFAFA", lw=2.4, zorder=3 + i))
ax.add_patch(Rectangle((1.55, yc - .15 + .1), .3, .22, fc=RD, ec="none", zorder=8)); ax.add_patch(Rectangle((1.95, yc + .25 + .1), .18, .14, fc=BL, ec="none", zorder=8))
txt(1.5, yc - 1.25, "crop: $4\\times40\\times40$", 13.5)
box(2.65, yc - .65, 1.9, 1.3, "RGB ‖ difference\nto frame before", YE, YF, 13); arr((2.15, yc), (2.65, yc), ms=18)
txt(3.6, yc + .95, "6 ch × 4 frames", 13)
specs = [("Stem", "conv 3×3, stride 1\n+ T-conv + block", "24 × $40^2$ (1 px)", 1.9), ("Down ×2", "conv 3×3, stride 2\n+ block", "48 × $20^2$ (2 px)", 1.65),
         ("Down ×2", "conv 3×3, stride 2\n+ block", "96 × $10^2$ (4 px)", 1.4), ("Down ×2", "conv 3×3, stride 2\n+ block", "192 × $5^2$ (8 px)", 1.15)]
for i, (n, d, o, h) in enumerate(specs):
    x = 5.25 + 2.65 * i
    box(x, yc - h / 2, 2.15, h, f"{n}", OR, OF, 15.5, True)
    txt(x + 1.07, yc - h / 2 - .45, d, 12, va="top")
    txt(x + 1.07, yc + h / 2 + .3, o, 13)
    arr((x - .7 + (0 if i else .0), yc), (x, yc), ms=18)
box(15.95, yc - .6, 2.0, 1.2, "last frame\nmean ‖ max", K, fs=14); arr((15.4, yc), (15.95, yc), ms=18)
box(18.55, yc - .6, 1.8, 1.2, "Linear\n384 → 256", K, fs=14); arr((17.95, yc), (18.55, yc), ms=18)
plus(21.0, yc); arr((20.35, yc), (20.7, yc), ms=18)
txt(21.0, yc - .95, "+ position\n(panel a)", 12.5, va="top")
box(21.85, yc - .5, 1.3, 1.0, "crop\nfeature", OR, OF, 14); arr((21.3, yc), (21.85, yc), ms=18)
txt(23.3, yc, "→ $z_t$", 15, ha="left")
txt(.85, 3.85, "Block = BN–ReLU–conv 1×3×3–BN–ReLU–causal T-conv (present + 2 earlier frames), residual. T-conv: the time convolution of run A, so the last frame has seen all 4.",
    12.5, "#757575", ha="left")

# ---------------------------------------------------------------- (c) online timing
panel(.45, .3, 24.5, 2.95, "(c) Which frames a step crops (window of 16 frames, step $k=3$)")
x0, fw, yt = 1.0, .78, 1.15
for f in range(16):
    used, seen = 3 <= f <= 7, f <= 7
    ax.add_patch(Rectangle((x0 + f * fw, yt), fw - .08, .62, fc=OF if used else ("#FAFAFA" if seen else LG), ec=OR if used else (K if seen else G), lw=2.2, zorder=3,
                           hatch=None if seen else "//"))
    txt(x0 + f * fw + (fw - .08) / 2, yt + .31, str(f), 12.5, K if seen else G)
txt(x0 + 3 * fw, yt - .32, "$2k{-}3$: only for the first difference", 12, OR, ha="left")
txt(x0 + 7.9 * fw, yt + 1.0, "step $k$ is labelled by frame $2k{+}1$", 12.5, K)
arr((x0 + 7.4 * fw, yt + .85), (x0 + 7.4 * fw, yt + .64), ms=14, lw=2.2)
txt(x0 + 12 * fw, yt - .32, "not seen by step 3", 12.5, G)
txt(14.0, 1.75, "Each step crops at its own place-map peaks: RGB of frames $2k{-}2,\\ldots,2k{+}1$,\ndifferences with the frame before; before frame 0 the first frame repeats.\n"
    "The 8 steps of a window give 8 online scores, as in run A.", 13.5, K, ha="left")

out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "zoom_branch")
fig.savefig(out + ".png", dpi=110, facecolor="white"); fig.savefig(out + ".pdf", facecolor="white")
