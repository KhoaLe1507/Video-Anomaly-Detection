"""Figure of 2_lstm_v2 and 2_slots_v2 (movad_scratch/model.py, slots.py). Run: python docs/figures/draw_architecture_v2.py"""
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
PU, PF = "#8E24AA", "#F3E5F5"
W, H = 25.4, 21.6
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


def grid(x, y, n, s, ec, fc):
    for i in range(n):
        for j in range(n):
            ax.add_patch(Rectangle((x + i * s, y + j * s), s, s, ec=ec, fc=fc, lw=1.6, zorder=3))


def bank(x, y, title, kind, tc=K):
    """8 cells drawn for the 16 slots."""
    ax.add_patch(FancyBboxPatch((x, y), 1.25, 5.3, boxstyle="round,pad=0,rounding_size=0.06", ec=G, fc="white", lw=2.6, zorder=3))
    on = {"all": 6, "top": 3}[kind]
    ys = [4.6, 3.95, 3.3, 1.45, .8, .15]
    for n, yy in enumerate(ys):
        act = n < 3
        ec, fc = (BL, BF) if kind == "all" else ((BL, BM) if act else (G, LG))
        ax.add_patch(Rectangle((x + .13, y + yy), .99, .55, ec=ec, fc=fc, lw=2.4, zorder=4))
    txt(x + .625, y + 2.65, "⋮", 22, BL if kind == "all" else G)
    txt(x + .625, y + 5.6, title, 15, tc)


# ---------------------------------------------------------------- (a) pipeline
txt(.5, 21.05, "(a) Overall pipeline: two branches on one encoder, trained from scratch", 20, "#212121", True, ha="left")
for i in range(4):                                                           # window of 4 frames
    x, y = .45 + .27 * i, 16.05 + .2 * i
    ax.add_patch(FancyBboxPatch((x, y), 2.0, 1.25, boxstyle="round,pad=0,rounding_size=0.07", ec="#BDBDBD" if i < 3 else K, fc="#FAFAFA", lw=2.6, zorder=3 + i))
x, y = .45 + .81, 16.65                                                      # newest frame: a small road
ax.add_patch(Polygon([(x + .3, y + .06), (x + 1.7, y + .06), (x + 1.1, y + .75), (x + .9, y + .75)], fc="#CFD8DC", ec="none", zorder=7))
ax.plot([x + 1, x + 1], [y + .12, y + .68], color="white", lw=2.5, ls=(0, (2, 1.6)), zorder=8)
ax.add_patch(Rectangle((x + 1.05, y + .42), .24, .17, fc=BL, ec="none", zorder=8)); ax.add_patch(Rectangle((x + .62, y + .34), .28, .2, fc="#E53935", ec="none", zorder=8))
ax.plot([x + .05, x + 1.95], [y + .75, y + .75], color="#B0BEC5", lw=1.6, zorder=7)
txt(1.95, 15.55, "frames $t{-}3,\\ldots,t$\n$4\\times112\\times112$", 14.5)

ax.add_patch(FancyBboxPatch((3.95, 15.45), 8.2, 4.25, boxstyle="round,pad=0,rounding_size=0.12", ec=GR, fc="#F6FBF6", lw=3, zorder=1))
txt(8.05, 19.3, "Conv–Swin encoder (12.5M)", 18, "#2E7D32", True)
st = [("Conv", "×2", "$56^2$, 64", "white"), ("Conv", "×2", "$28^2$, 128", "white"), ("Swin", "×6", "$14^2$, 256", GF), ("Swin", "×2", "$7^2$, 512", GF)]
hs = [2.3, 1.95, 1.6, 1.25]
for i, ((n, r, d, f), h) in enumerate(zip(st, hs)):
    x = 4.25 + 1.97 * i
    box(x, 16.95 - h / 2, 1.5, h, f"{n}\n{r}", GR, f, 16.5, True)
    txt(x + .75, 18.55, f"Stage {i + 1}\n{d}", 13)
    if i:
        arr((x - .47, 16.95), (x, 16.95), ms=20)
arr((3.35, 16.95), (4.25, 16.95))

# frame branch
box(13.3, 18.6, 8.6, 1.75, "", GR, "#F6FBF6", z=1)
txt(17.6, 20.65, "Frame branch", 18, "#2E7D32", True)
box(13.6, 18.85, 2.3, 1.2, "Squeeze +\n6×6 pooling", K, fs=15); box(16.5, 18.85, 1.9, 1.2, "MLP", K, fs=16)
arr((15.9, 19.45), (16.5, 19.45)); arr((18.4, 19.45), (19.2, 19.45))
box(19.2, 18.95, 2.4, 1.0, "frame logits $z^{f}_t$", GR, GF, 14.5)
arr((11.66, 17.2), (12.65, 17.2), (12.65, 19.45), (13.6, 19.45))
# memory branch
box(13.3, 13.35, 8.6, 3.75, "", BL, "#F7FBFF", z=1)
txt(17.6, 12.98, "Memory branch", 18, BL, True)
grid(13.75, 15.45, 4, .28, BL, BF); grid(14.0, 14.05, 2, .28, BL, BM)
txt(14.3, 16.82, "196 region tokens", 13); txt(14.3, 13.75, "49 scene tokens", 13)
arr((14.95, 16.0), (15.7, 15.5), c=BL, ms=20); arr((14.65, 14.35), (15.7, 15.05), c=BL, ms=20)
for o in (.14,):
    box(15.7 + o, 14.5 + o, 2.6, 1.5, "", BL, BM, z=2)
box(15.7, 14.5, 2.6, 1.5, "Memory\nLSTM  |  SlotSSM", BL, BM, 14.5, True, z=3)
box(19.2, 14.75, 2.4, 1.0, "correction $\\Delta z_t$", BL, BF, 14.5)
arr((18.3, 15.25), (19.2, 15.25), c=BL)
txt(20.4, 14.42, "last layer\nzero-initialized", 12.5, va="top")
box(19.2, 16.15, 2.4, .68, "state over frames", YE, YF, 13)
arr((19.2, 16.49), (17.2, 16.49), (17.2, 16.24), c=YE, lw=2.6, ms=18)
# taps from stages 3 and 4
arr((8.94, 16.15), (8.94, 14.6), (12.4, 14.6), (12.4, 16.0), (13.75, 16.0), c=BL, ls="-")
arr((10.91, 16.32), (10.91, 14.25), (14.0, 14.25), c=BL)
txt(8.8, 14.6, "stage 3", 13, BL, ha="right"); txt(10.78, 14.22, "stage 4", 13, BL, ha="right")
box(3.95, 12.95, 8.2, .8, "tokens of each map:  [ mean over time ; newer − older half-window ]", YE, YF, 13.5)
# sum
plus(22.75, 17.2)
arr((21.6, 19.45), (22.75, 19.45), (22.75, 17.5)); arr((21.6, 15.25), (22.75, 15.25), (22.75, 16.9), c=BL)
box(23.45, 16.45, 1.6, 1.5, "Anomaly\nscore\n$p_t$", OR, OF, 14.5, True); arr((23.05, 17.2), (23.45, 17.2), ms=20)
txt(24.25, 16.15, "softmax", 13)
txt(23.7, 21.35, "Training loss", 14, K, True)
box(22.3, 20.1, 2.8, 1.1, "$\\mathcal{L}=\\mathrm{CE}(z^f_t+\\Delta z_t)$\n$+\\;0.3\\;\\mathrm{CE}(z^f_t)$", YE, YF, 13.5)

# ---------------------------------------------------------------- (b) LSTM
def panel(x, y, w, h, t):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.12", ec=G, fc="#FDFDFD", lw=2.8, ls=(0, (6, 4)), zorder=0))
    txt(x + .4, y + h - .42, t, 18, "#212121", True, ha="left")


panel(.45, 9.05, 24.5, 3.4, "(b) LSTM v2 memory (3.61M)")
yb = 10.3
arr((.8, yb), (2.5, yb)); txt(1.6, yb + .5, "245 tokens\n× 256", 13.5)
box(2.5, yb - .6, 2.5, 1.2, "Linear\n256 → 32", K, fs=15.5); arr((5, yb), (5.8, yb))
box(5.8, yb - .6, 2.7, 1.2, "Flatten +\nLinear → 256", K, fs=15.5); arr((8.5, yb), (9.6, yb))
for o in (.14,):
    box(9.6 + o, yb - .65 + o, 2.7, 1.3, "", BL, BM, z=2)
box(9.6, yb - .65, 2.7, 1.3, "LSTM\n2 layers × 256", BL, BM, 16, True, z=3)
arr((12.44, yb + .1), (14.3, yb + .1))
box(14.3, yb - .5, 2.2, 1.2, "MLP head", K, fs=16); arr((16.5, yb + .1), (17.6, yb + .1), c=BL)
box(17.6, yb - .4, 1.7, 1.0, "$\\Delta z_t$", BL, BF, 17)
box(9.7, 11.5, 2.75, .66, "$(h,c)$ kept over frames", YE, YF, 12.5); arr((11.1, 11.5), (11.1, yb + .9), c=YE, lw=2.6, ms=18)
txt(22.15, yb + .1, "One state for\nthe whole scene;\ntoken positions kept\nby flattening", 14, "#757575")

# ---------------------------------------------------------------- (c) slots
panel(.45, .4, 24.5, 8.3, "(c) Slots v2 memory: sparse-gated SlotSSM (2.62M), block × 2")
y0, ym = 1.45, 4.1
arr((.75, ym), (2.35, ym)); txt(1.5, ym + .52, "245 tokens\n× 256", 13.5)
box(2.35, ym - .85, 1.9, 1.7, "Cross-\nAttention", K, fs=16)
bank(4.95, y0, "slots ($K{=}16$)", "all")
for yy in (6.0, 4.4, 2.0):
    arr((4.25, ym + (yy - ym) * .3), (4.95, yy), ms=18, lw=2.4, z=6)
arr((6.2, ym), (7.0, ym)); box(7.0, ym - .85, 1.75, 1.7, "Gate\n(top-4)", K, fs=16)
bank(9.5, y0, "active ($k{=}4$)", "top", BL)
arr((8.75, ym + .4), (9.5, 5.5), z=6, c=BL, ms=18, lw=2.4); arr((8.75, ym - .4), (9.5, 2.5), z=6, c=G, ls="--", ms=18, lw=2.4)
txt(10.125, y0 - .32, "frozen ($K{-}k{=}12$)", 14, G)
box(11.95, 4.75, 2.1, 1.5, "SSM\nstate update", BL, BF, 16)
arr((10.75, 5.85), (11.95, 5.7), c=BL, ms=18, lw=2.4); arr((10.75, 5.15), (11.95, 5.3), c=BL, ms=18, lw=2.4)
box(11.75, 6.75, 2.5, .82, "one state per slot,\nkept over frames", YE, YF, 12.5); arr((13, 6.75), (13, 6.25), c=YE, lw=2.6, ms=18)
box(14.9, 3.45, 2.2, 2.8, "", K); txt(16, 5.4, "Slot Self-\nAttention", 16, "black")
box(15.1, 3.65, 1.8, .85, "Q: active\nK,V: all", YE, YF, 13, True, z=5)
arr((14.05, 5.5), (14.9, 5.5), c=BL); arr((10.75, 4.0), (14.9, 4.0), c=G, ls="--", lw=2.6); txt(12.7, 3.7, "all slots", 13, G)
bank(17.75, y0, "slots (updated)", "top")
arr((17.1, 5.6), (17.75, 5.8), z=6, c=BL, ms=18, lw=2.4); arr((17.1, 5.1), (17.75, 5.0), z=6, c=BL, ms=18, lw=2.4)
arr((10.75, 2.3), (17.75, 2.3), c=G, ls="--"); txt(14.3, 1.98, "frozen slots: slot and SSM state unchanged", 13, G)
arr((19.0, ym), (19.75, ym)); txt(19.38, ym + .35, "×2", 13.5)
box(19.75, ym - .75, 1.75, 1.5, "Gated\nAttention\nPooling", K, fs=14); arr((21.5, ym), (21.95, ym), ms=20)
box(21.95, ym - .55, 1.2, 1.1, "MLP\nhead", K, fs=14.5); arr((23.15, ym), (23.6, ym), c=BL, ms=20)
box(23.6, ym - .5, 1.1, 1.0, "$\\Delta z_t$", BL, BF, 16)
for yy, f, e, s in ((1.55, BM, BL, "active slot (updated this frame)"), (.98, LG, G, "frozen slot (read-only)")):
    ax.add_patch(Rectangle((19.75, yy - .15), .5, .32, fc=f, ec=e, lw=2.4, zorder=4)); txt(20.4, yy, s, 13.5, ha="left")
txt(.85, .98, "Slots restart from learned vectors at every frame;\nonly the SSM states link frames. 6 of 16 slots drawn.", 13, G, ha="left")

out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "architecture_v2")
fig.savefig(out + ".png", dpi=110, facecolor="white"); fig.savefig(out + ".pdf", facecolor="white")
