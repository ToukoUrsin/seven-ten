"""gen_tex.py: paints the daruma's textures once (numpy + PIL), written next to the scenes.

Outputs in film/tex/: daruma_col.png (sRGB paint), daruma_gold.png (gold leaf mask), daruma_wear.png (R rub wear,
G chip, B face), daruma_eye1.png / daruma_eye2.png (16-bit distance fields for the ink of each eye: the shader
thresholds them, so the ink can spread into the paper on screen), base_drawing.png (the boy's crayon wish),
base_drawing2.png (the daughter's).
"""
import math, sys, pathlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "lib"))
from daruma_geo import prof, H, R, FZ, FA, FB, EZ, EX, ER, FS, face_xf, face_e

OUT = HERE / "tex"; OUT.mkdir(exist_ok=True)
TW, TH = int(sys.argv[1]) if len(sys.argv) > 1 else 4096, (int(sys.argv[1]) // 2 if len(sys.argv) > 1 else 2048)
tu = (np.arange(TW) + 0.5) / TW; tv = (np.arange(TH) + 0.5) / TH
TA = tu * 2 * math.pi - math.pi; TZ = tv * H
Z, A = np.meshgrid(TZ, TA, indexing="ij")
RR = prof(Z); S = A * RR
rng = np.random.default_rng(11)

def smooth_noise(cells_a, cells_z, seed, octaves=3):
    """tileable-in-u smooth noise (~N(0,1)), cubic zoom of a coarse random grid."""
    from scipy.ndimage import zoom
    g = np.random.default_rng(seed); out = np.zeros((TH, TW)); amp = 1.0; tot = 0
    for o in range(octaves):
        ca, cz = cells_a * 2 ** o, cells_z * 2 ** o
        c = g.standard_normal((cz + 4, ca))
        c = np.concatenate([c[:, -2:], c, c[:, :2]], 1)
        f = zoom(c, (TH / (cz + 4) * 1.0, (TW * (ca + 4) / ca) / (ca + 4)), order=3)
        off = int(round(2 * TW / ca))
        f = f[:TH, off:off + TW]
        if f.shape != (TH, TW): f = np.pad(f, ((0, TH - f.shape[0]), (0, TW - f.shape[1])), mode="edge")
        out += amp * f; tot += amp; amp *= 0.5
    return out / tot

def sstep(e, w=0.00035):
    return np.clip(0.5 - e / w, 0, 1)

wob_fine = smooth_noise(160, 40, 5, 2)
wob_mid = smooth_noise(40, 10, 6, 3)
fibre = smooth_noise(900, 220, 7, 1)

RED = np.array([0.66, 0.045, 0.030]); CREAM = np.array([0.87, 0.82, 0.71])
WHITE = np.array([0.91, 0.87, 0.79]); INK = np.array([0.013, 0.011, 0.010]); GOLD = np.array([0.83, 0.60, 0.24])
PAPER = np.array([0.74, 0.66, 0.52])

col = np.zeros((TH, TW, 3)); col[:] = RED
shade = 0.86 + 0.14 * np.clip(Z / H * 1.5, 0, 1) + 0.035 * wob_mid + 0.01 * fibre
col *= shade[..., None]

def put(mask, c):
    global col
    col = col * (1 - mask[..., None]) + np.asarray(c) * mask[..., None]

gold = np.zeros((TH, TW)); ink = np.zeros((TH, TW))

# ---- face: gofun white, slightly lumpy edge, a faint warm wash
ef = face_e(S, Z) - 1
m_face = sstep(ef * 0.03 + 0.00020 * wob_fine + 0.00040 * wob_mid, 0.00035)   # a hand-painted edge: the red was brushed round the dried gofun
brush = smooth_noise(14, 260, 11, 2)                     # gofun brush drag: long streaks across the face
facecol = CREAM[None, None, :] * (0.955 + 0.03 * wob_mid[..., None] + 0.02 * fibre[..., None] + 0.008 * brush[..., None])
facecol = facecol * (1 - 0.06 * np.clip(ef + 0.25, 0, 0.25)[..., None] / 0.25 * np.array([0.0, 0.25, 0.7]))   # warmer, thinner at the rim
col = col * (1 - m_face[..., None]) + facecol * m_face[..., None]
# where the red brush stopped at the face it pooled: a thin darker, thicker lacquer line just outside the white
_lap = np.exp(-((ef * 0.03 + 0.00020 * wob_fine + 0.00040 * wob_mid + 0.0006) / 0.00045) ** 2) * (1 - m_face) * (0.55 + 0.45 * np.clip(0.5 + wob_mid, 0, 1))
col = col * (1 - 0.30 * _lap[..., None])

# ---- blank eyes (white, a soft grey rim where the gofun was laid thicker)
for sx in (-1, 1):
    d = np.sqrt((S - sx * EX) ** 2 + (Z - EZ) ** 2) - ER + 0.00040 * wob_fine
    put(sstep(d, 0.0003), WHITE * (0.975 + 0.012 * brush[..., None] + 0.02 * fibre[..., None]))   # brushed gofun, not a flat disc
    put(sstep(np.abs(d) - 0.0004, 0.0006) * 0.05, np.array([0.70, 0.66, 0.60]))   # gofun laid thicker: a faint edge

# ---- brush strokes: a solid sumi body, edge roughness, dry-brush streaks only in the tail
def stroke(path, w0, w1, seed, dry_start=0.55, lanes=34):
    g = np.random.default_rng(seed)
    P = np.array([face_xf(s_, z_) for s_, z_ in path], float); w0 *= FS * 1.35; w1 *= FS * 1.2     # a loaded brush: bold strokes
    n = 220
    tt = np.linspace(0, 1, len(P)); seg = np.linspace(0, 1, n)
    pts = np.array([np.interp(seg, tt, P[:, k]) for k in (0, 1)]).T
    for _ in range(10):
        pts[1:-1] = 0.25 * pts[:-2] + 0.5 * pts[1:-1] + 0.25 * pts[2:]
    L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]); sn = L / L[-1]
    tan = np.gradient(pts, axis=0); tan /= np.linalg.norm(tan, axis=1, keepdims=True) + 1e-12
    nor = np.stack([-tan[:, 1], tan[:, 0]], 1)
    wprof = w1 + (w0 - w1) * (1 - sn) ** 0.85
    wprof *= 0.80 + 0.20 * np.clip(sn / 0.08, 0, 1)            # the brush lands round, then presses
    lane_cut = dry_start + (1 - dry_start) * g.random(lanes) ** 0.7
    lane_den = 0.975 + 0.025 * g.random(lanes)
    m = np.zeros((TH, TW))
    pad = w0 + 0.001
    s0, s1 = pts[:, 0].min() - pad, pts[:, 0].max() + pad
    z0, z1 = pts[:, 1].min() - pad, pts[:, 1].max() + pad
    r0, r1 = np.searchsorted(TZ, z0), np.searchsorted(TZ, z1)
    for rs in range(r0, r1, 24):
        re = min(r1, rs + 24)
        Ss, Zs = S[rs:re], Z[rs:re]
        sel = (Ss > s0) & (Ss < s1)
        if not sel.any(): continue
        q = np.stack([Ss[sel], Zs[sel]], -1)
        d2 = ((q[:, None, :] - pts[None, :, :]) ** 2).sum(-1)
        k = d2.argmin(1)
        rel = q - pts[k]
        o = (rel * nor[k]).sum(-1); al = (rel * tan[k]).sum(-1)
        w = wprof[k]
        s = sn[k]
        # past the ends: round cap at the start, the tail ends where the width does
        edge = np.where((k == 0) & (al < 0), np.sqrt(o ** 2 + al ** 2) - w, np.abs(o) - w)
        edge = np.where((k == n - 1) & (al > 0), np.sqrt(o ** 2 + al ** 2) - w, edge)
        edge = edge + 0.00012 * wob_fine[rs:re][sel] + 0.00005 * fibre[rs:re][sel]
        lane = np.clip(((o / np.maximum(w, 1e-6)) * 0.5 + 0.5) * lanes, 0, lanes - 1).astype(int)
        dry = np.where(s < lane_cut[lane], 1.0, np.clip(1 - (s - lane_cut[lane]) * 18, 0, 1))
        val = sstep(edge, 0.00016) * dry * lane_den[lane]
        sub = m[rs:re]; cur = sub[sel]; sub[sel] = np.maximum(cur, val); m[rs:re] = sub
    return m

# ---- a soft warm airbrush ring round each eye (gofun blush), then the brush strokes
ORANGE = np.array([0.93, 0.50, 0.16])
spray = np.random.default_rng(17).random((TH, TW))
for sx in (-1, 1):
    r_ = np.hypot(S - sx * EX, Z - EZ)
    ring = np.exp(-((r_ - ER * 1.10) / (ER * 0.38)) ** 2) * (r_ > ER * 0.98)
    put(np.clip(ring * (0.80 + 0.35 * (spray - 0.5)) * m_face, 0, 1) * 0.35, ORANGE)
for sx in (-1, 1):
    # crane brows: a heavy round head near the centre, a long rising sweep, a dry tip
    ink = np.maximum(ink, stroke([(sx * 0.0040, 0.0960), (sx * 0.0100, 0.1012), (sx * 0.0180, 0.1036), (sx * 0.0260, 0.1012), (sx * 0.0320, 0.0962)], 0.0033, 0.0005, 21 + sx))
    ink = np.maximum(ink, stroke([(sx * 0.0115, 0.1062), (sx * 0.0200, 0.1088), (sx * 0.0290, 0.1066)], 0.0014, 0.0003, 25 + sx, dry_start=0.45))
    # tortoise moustache: from under the nose, out and down, curling up at the end
    ink = np.maximum(ink, stroke([(sx * 0.0020, 0.0742), (sx * 0.0095, 0.0732), (sx * 0.0175, 0.0690), (sx * 0.0222, 0.0630), (sx * 0.0205, 0.0592)], 0.0029, 0.0006, 31 + sx))
    # beard: long soft strokes fanning out from the chin, drawn fast, dry at the tips
    for k in range(3):
        bs = 0.0045 + 0.0050 * k; bz = 0.0655 - 0.0010 * k
        ink = np.maximum(ink, stroke([(sx * bs, bz), (sx * (bs + 0.0030 + 0.0012 * k), bz - 0.0040), (sx * (bs + 0.0075 + 0.0030 * k), bz - 0.0062 + 0.0012 * k)], 0.0006, 0.0001, 41 + k + 5 * sx, dry_start=0.25))
ink = np.maximum(ink, stroke([(0.0, 0.0648), (0.0, 0.0600), (0.0004, 0.0568)], 0.0011, 0.0003, 45, dry_start=0.4))
ink = np.maximum(ink, stroke([(-0.0022, 0.0792), (-0.0008, 0.0776), (0.0008, 0.0776), (0.0022, 0.0792)], 0.0008, 0.0006, 51, dry_start=0.9))
ink = ink * np.clip(m_face * 1.15, 0, 1)
inkc = INK[None, None, :] + (1 - np.clip(ink, 0, 1))[..., None] * np.array([0.10, 0.08, 0.06]) + 0.012 * wob_fine[..., None]
col = col * (1 - ink[..., None]) + np.clip(inkc, 0, 1) * ink[..., None]

# ---- gold: leaf-shaped brush petals round the belly and beside the cheeks, 福入 on the belly, a band at the base
def petal(s0, z0, s1, z1, wmax, seed, bend=0.0):
    """one loaded flat-brush stroke: lands wide, lifts to a point (s0,z0) -> (s1,z1)."""
    dx, dz = s1 - s0, z1 - z0; L = math.hypot(dx, dz); tx, tz = dx / L, dz / L
    al = ((S - s0) * tx + (Z - z0) * tz) / L; o = (S - s0) * (-tz) + (Z - z0) * tx
    o = o - bend * L * np.sin(np.clip(al, 0, 1) * math.pi)
    w = wmax * np.clip(al / 0.18, 0, 1) ** 0.5 * np.clip((1 - al) / 0.82, 0, 1) ** 0.8
    e = np.abs(o) - w + 0.00010 * wob_fine
    e = np.where((al < -0.02) | (al > 1.0), 1.0, e)
    streak = 0.88 + 0.12 * np.sin(o / max(wmax, 1e-5) * 9 + seed)
    return sstep(e, 0.00016) * streak
for sx in (-1, 1):
    for k in range(5):                                           # belly petals, upright, round the flank
        sp = sx * (0.031 + 0.0118 * k); zt = 0.047 - 0.0012 * k
        gold = np.maximum(gold, petal(sp, zt, sp + sx * 0.0012, 0.019 + 0.0010 * k, 0.0029, k + 3 * sx, bend=0.03 * sx))
    for k in range(3):                                           # cheek petals pointing in at the face
        sp = sx * (FA + 0.0075 + 0.0022 * k); zp = FZ + 0.012 - 0.012 * k
        gold = np.maximum(gold, petal(sp + sx * 0.0070, zp + 0.0030, sp - sx * 0.0005, zp - 0.0006, 0.0021, 10 + k + 3 * sx))
    gold = np.maximum(gold, petal(sx * (FA + 0.004), FZ + FB + 0.0130, sx * (FA + 0.020), FZ + 0.004, 0.0020, 20 + sx, bend=0.06 * sx))   # a long sweep down the hood
gold = gold * (np.abs(A) < 3.0)

# 福入 rendered with an OFL brush font, mapped onto the belly in arc-length space
font = ImageFont.truetype(str(HERE / "fonts" / "YujiSyuku-Regular.ttf"), 600)
im = Image.new("L", (1300, 700), 0); dr = ImageDraw.Draw(im)
dr.text((40, 20), "福入", font=font, fill=255)
bbox = im.getbbox(); im = im.crop(bbox)
glyph = np.asarray(im, float) / 255.0
gh, gw = glyph.shape
BW = 0.046; BH = BW * gh / gw; BZ = 0.029          # belly lettering: 5.0 cm wide, centred at z = 3.4 cm
uu = (S + BW / 2) / BW; vv = 1 - (Z - (BZ - BH / 2)) / BH
inside = (uu >= 0) & (uu < 1) & (vv >= 0) & (vv < 1) & (np.abs(A) < 1.3)
gi = np.clip((vv * (gh - 1)).astype(int), 0, gh - 1); gj = np.clip((uu * (gw - 1)).astype(int), 0, gw - 1)
belly = np.where(inside, glyph[gi, gj], 0.0)
gold = np.maximum(gold, belly)
# back: the wish for the house, 家内安全 (safety of the family), one vertical gold column on the back
Ab = np.where(A > 0, A - math.pi, A + math.pi); Sb = Ab * np.maximum(prof(Z), 1e-6)
col_im = Image.new("L", (700, 4 * 700), 0); dc = ImageDraw.Draw(col_im)
for k, ch in enumerate("家内安全"):
    dc.text((350, 350 + k * 680), ch, font=font, fill=255, anchor="mm")
col_im = col_im.crop(col_im.getbbox()); vg = np.asarray(col_im, float) / 255.0
vh, vw = vg.shape
VH = 0.062; VW = VH * vw / vh; VZ = 0.066
uu = (Sb + VW / 2) / VW; vv = 1 - (Z - (VZ - VH / 2)) / VH
inside = (uu >= 0) & (uu < 1) & (vv >= 0) & (vv < 1) & (np.abs(Ab) < 1.0)
back = np.where(inside, vg[np.clip((vv * (vh - 1)).astype(int), 0, vh - 1), np.clip((uu * (vw - 1)).astype(int), 0, vw - 1)], 0.0)
gold = np.maximum(gold, back)
# base band
gold = np.maximum(gold, sstep(np.abs(Z - 0.0145 - 0.00012 * np.sin(S * 300) - 0.00008 * wob_fine) - 0.0006) * 1.0)
gold = gold * np.clip(0.85 + 0.15 * fibre, 0, 1)
put(gold, GOLD)

# ---- the paper base where the clay weight is
base = sstep(Z - 0.0075, 0.0015)
put(base, PAPER[None, None, :] * (0.93 + 0.05 * wob_mid[..., None] + 0.035 * fibre[..., None]))   # unbleached paper, mottled

# ---- wear: rubbed where hands and floors touch (equator band and base ring), chip on the viewer's right rim
rub = np.clip(0.55 * np.exp(-((Z - 0.045) / 0.020) ** 2) + 0.75 * np.exp(-((Z - 0.010) / 0.006) ** 2)
              + 0.30 * np.exp(-((Z - H * 0.93) / 0.008) ** 2), 0, 1)
rub = np.clip(rub * (0.55 + 0.45 * wob_mid) + 0.10 * wob_fine, 0, 1)        # rubbed patches, not speckle
chip_c = (0.050 * 1.0, 0.0475)        # (S, Z) on the right side of the belly, toward the camera
cd = np.sqrt(((S - chip_c[0]) / 1.3) ** 2 + (Z - chip_c[1]) ** 2) - 0.0040 + 0.0012 * wob_fine + 0.0006 * wob_mid
chip = sstep(cd, 0.0004)

def save8(name, arr):
    Image.fromarray((np.clip(arr, 0, 1) * 255 + 0.5).astype(np.uint8)[::-1]).save(OUT / name)

def save16(name, arr):
    Image.fromarray((np.clip(arr, 0, 1) * 65535 + 0.5).astype(np.uint16)[::-1]).save(OUT / name)

save8("daruma_col.png", np.clip(col, 0, 1) ** (1 / 2.2))
save8("daruma_gold.png", gold)
save8("daruma_wear.png", np.stack([rub, chip, m_face], -1))
# eye ink distance fields: value = distance from the eye centre / (2 ER), with paper-fibre wobble on the spreading front
for k, sx in ((1, 1), (2, -1)):                  # eye1 = the daruma's left = viewer's right (+S), painted first
    th = np.arctan2(Z - EZ, S - sx * EX); gr = np.random.default_rng(70 + k)
    lobe = sum(gr.uniform(0.008, 0.022) / m * np.sin(m * th + gr.uniform(0, 6.28)) for m in range(2, 8))   # a brush-filled disc is never round
    d = np.sqrt((S - sx * EX) ** 2 + (Z - EZ) ** 2) * (1 + lobe) + 0.00018 * wob_fine + 0.00010 * fibre
    save16("daruma_eye%d.png" % k, d / (2 * ER))
print("daruma textures", TW, TH, "written to", OUT)

# ---- the crayon wishes on the base (planar decal, 1024 px = 7 cm)
def crayon_line(dr, pts, width, colr, seed, closed=False):
    """a child's crayon line: a wobbling hand, overshoot at the ends, pressure that comes and goes, gone over twice."""
    g = np.random.default_rng(seed)
    P = np.array(pts, float)
    if closed: P = np.vstack([P, P[:1]])
    seg = np.linalg.norm(np.diff(P, axis=0), axis=1); L = seg.sum()
    n = max(8, int(L / 2.5))
    cum = np.concatenate([[0], np.cumsum(seg)]); ss = np.linspace(0, L, n)
    Q = np.stack([np.interp(ss, cum, P[:, k]) for k in (0, 1)], 1)
    tan = np.gradient(Q, axis=0); tan /= np.linalg.norm(tan, axis=1, keepdims=True) + 1e-9
    nor = np.stack([-tan[:, 1], tan[:, 0]], 1)
    for pas in range(2):
        w = np.cumsum(g.normal(0, 1.0, n)); kw = min(25, n); w = np.convolve(w - w.mean(), np.ones(kw) / kw, mode="same")
        w = w / (np.abs(w).max() + 1e-9) * g.uniform(4, 8)
        over = g.uniform(6, 16)
        R_ = Q + nor * w[:, None] + nor * (pas * g.uniform(-4, 4))
        if not closed:
            R_ = np.vstack([R_[0] - tan[0] * over * np.linspace(1, 0, 6)[:, None], R_, R_[-1] + tan[-1] * over * np.linspace(0, 1, 6)[:, None]])
        kp = min(15, len(R_)); pr = 0.75 + 0.35 * np.convolve(g.random(len(R_)), np.ones(kp) / kp, mode="same")
        for (x, y), p in zip(R_, pr):
            r = width / 2 * p * (0.85 if pas else 1.0)
            a = int(colr[3] * min(1.0, p) * (0.55 if pas else 1.0))
            dr.ellipse((x - r, y - r, x + r, y + r), fill=(*colr[:3], a))


def crayon_circle(dr, cx, cy, r, width, colr, seed):
    g = np.random.default_rng(seed); a0 = g.uniform(0, 6.28)
    pts = [(cx + r * (1 + 0.06 * math.sin(3 * t + a0)) * math.cos(t + a0), cy + r * (1 + 0.06 * math.sin(2 * t)) * math.sin(t + a0))
           for t in np.linspace(0, 2 * math.pi * 1.08, 40)]
    crayon_line(dr, pts, width, colr, seed)

def drawing(name, kind):
    N = 1024
    im = Image.new("RGBA", (N, N), (0, 0, 0, 0)); dr = ImageDraw.Draw(im)
    red = (178, 34, 30, 235); blue = (40, 60, 140, 230)
    if kind == 1:                     # thick, pressed hard (a five-year-old; it must read at a glance)
        # a house on the right (roof, door), a stick-figure dad with a briefcase walking toward it
        crayon_line(dr, [(600, 560), (760, 420), (920, 560)], 30, red, 1)
        crayon_line(dr, [(625, 555), (625, 760), (895, 760), (895, 555)], 30, red, 2)
        crayon_line(dr, [(735, 760), (735, 650), (790, 650), (790, 760)], 27, red, 3)
        cx, cy = 300, 470
        crayon_circle(dr, cx, cy, 55, 30, red, 11)
        crayon_line(dr, [(cx, cy + 55), (cx + 10, cy + 230)], 30, red, 4)
        crayon_line(dr, [(cx + 10, cy + 230), (cx - 60, cy + 340)], 30, red, 5)
        crayon_line(dr, [(cx + 10, cy + 230), (cx + 90, cy + 330)], 30, red, 6)
        crayon_line(dr, [(cx - 90, cy + 120), (cx + 5, cy + 110), (cx + 110, cy + 150)], 30, red, 7)
        crayon_line(dr, [(cx + 110, cy + 150), (cx + 110, cy + 215), (cx + 190, cy + 215), (cx + 190, cy + 150), (cx + 110, cy + 150)], 27, red, 8)
        crayon_line(dr, [(cx + 140, cy + 150), (cx + 140, cy + 135), (cx + 160, cy + 135), (cx + 160, cy + 150)], 19, red, 9)
        crayon_line(dr, [(cx - 24, cy + 10), (cx - 8, cy + 24), (cx + 10, cy + 24), (cx + 24, cy + 8)], 17, red, 12)   # a smile
        for k in range(3):                                                       # motion lines: walking home
            crayon_line(dr, [(cx - 170, cy + 160 + 40 * k), (cx - 110, cy + 160 + 40 * k)], 19, red, 20 + k)
    else:
        # a small girl and a tall dad holding hands, a sun
        for (cx, cy, s) in ((380, 420, 1.0), (640, 560, 0.7)):
            crayon_circle(dr, cx, cy, 50 * s, 14, blue, int(cx) + 7)
            crayon_line(dr, [(cx, cy + 50 * s), (cx, cy + 260 * s)], 14, blue, int(cx))
            crayon_line(dr, [(cx, cy + 260 * s), (cx - 60 * s, cy + 380 * s)], 14, blue, int(cx) + 1)
            crayon_line(dr, [(cx, cy + 260 * s), (cx + 60 * s, cy + 380 * s)], 14, blue, int(cx) + 2)
        crayon_line(dr, [(300, 560), (380, 520), (470, 580), (560, 640), (640, 640), (720, 620)], 14, blue, 30)
        crayon_circle(dr, 830, 210, 70, 14, red, 77)
        for k in range(8):
            a = k * math.pi / 4
            crayon_line(dr, [(830 + 90 * math.cos(a), 210 + 90 * math.sin(a)), (830 + 130 * math.cos(a), 210 + 130 * math.sin(a))], 10, red, 40 + k)
    bb = im.getbbox(); cxm, cym = (bb[0] + bb[2]) / 2, (bb[1] + bb[3]) / 2
    im = im.transform(im.size, Image.AFFINE, (1, 0, cxm - N / 2, 0, 1, cym - N / 2))
    arr = np.asarray(im).astype(float)
    # waxy crayon grain: the paper's tooth shows through
    g = np.random.default_rng(3).random((N, N))
    arr[..., 3] *= np.clip(0.55 + 0.6 * g, 0, 1)
    Image.fromarray(arr.astype(np.uint8)).save(OUT / name)

drawing("base_drawing.png", 1)
drawing("base_drawing2.png", 2)
print("drawings written")
