"""gen_sil.py: the silhouettes thrown on the paper door in shot 12p (a kneeling mother and her son, in profile), drawn
as soft unions of ellipses and capsules (a 2D metaball: blur, then threshold), one image per moving part.
Writes film/tex/sil_<part>.png (white = solid, alpha mask in L) and sil.json (metres per image, pivot)."""
import json, math, pathlib, sys
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
OUT = pathlib.Path(__file__).resolve().parents[1] / "tex"
PX = 900.0                                    # pixels per metre
def canvas(x0, x1, z0, z1):
    W, H = int((x1 - x0) * PX), int((z1 - z0) * PX)
    im = Image.new("L", (W, H), 0); return im, ImageDraw.Draw(im), (x0, z1)
def P(o, x, z): return ((x - o[0]) * PX, (o[1] - z) * PX)
def ell(d, o, cx, cz, rx, rz, ang=0.0, n=48):
    pts = []
    for k in range(n):
        t = 2 * math.pi * k / n; x, z = rx * math.cos(t), rz * math.sin(t)
        c, s = math.cos(ang), math.sin(ang); pts.append(P(o, cx + c * x - s * z, cz + s * x + c * z))
    d.polygon(pts, fill=255)
def cap(d, o, a, b, r0, r1=None):
    r1 = r0 if r1 is None else r1
    (ax, az), (bx, bz) = a, b; dx, dz = bx - ax, bz - az; L = math.hypot(dx, dz) or 1e-6; nx, nz = -dz / L, dx / L
    d.polygon([P(o, ax + nx * r0, az + nz * r0), P(o, bx + nx * r1, bz + nz * r1), P(o, bx - nx * r1, bz - nz * r1), P(o, ax - nx * r0, az - nz * r0)], fill=255)
    ell(d, o, ax, az, r0, r0); ell(d, o, bx, bz, r1, r1)
def rot(p, c, a):
    x, z = p[0] - c[0], p[1] - c[1]; return (c[0] + math.cos(a) * x - math.sin(a) * z, c[1] + math.sin(a) * x + math.cos(a) * z)
def finish(im, blur=11):
    a = np.asarray(im.filter(ImageFilter.GaussianBlur(blur)), float) / 255.0
    a = np.clip((a - 0.45) * 12.0, 0, 1)                      # the soft union: blur, then a steep threshold
    return Image.fromarray((a * 255).astype(np.uint8))

def person(tag, k=1.0, hk=1.0, bow=0.35, bun=False, girl=False, arm_sep=False):
    """kneeling (seiza) in profile, facing +x. Lower part fixed; upper part pivots at the hip (0, 0.21 k)."""
    S = lambda x, z: (x * k, z * k)
    lo, dl, ol = canvas(-0.32 * k, 0.56 * k, -0.02 * k, 0.36 * k)
    ell(dl, ol, *S(-0.03, 0.17), 0.125 * k, 0.10 * k)                       # seat on the heels
    cap(dl, ol, S(0.0, 0.20), S(0.35, 0.115), 0.085 * k, 0.075 * k)          # thigh
    ell(dl, ol, *S(0.37, 0.085), 0.075 * k, 0.08 * k)                       # knee
    cap(dl, ol, S(0.36, 0.045), S(-0.06, 0.05), 0.045 * k, 0.05 * k)         # shin on the floor
    ell(dl, ol, *S(-0.13, 0.045), 0.075 * k, 0.04 * k, 0.15)                # feet, soles up
    hip = S(0.0, 0.21)
    up, du, ou = canvas(-0.30 * k, 0.45 * k, 0.06 * k, 1.12 * k)
    ell(du, ou, *S(0.0, 0.30), 0.13 * k, 0.13 * k)                          # hips (overlaps the seat)
    ell(du, ou, *S(0.01, 0.45), 0.105 * k, 0.17 * k, -0.05)                  # waist and back
    ell(du, ou, *S(0.035, 0.58), 0.10 * k, 0.09 * k)                        # chest
    ell(du, ou, *S(0.0, 0.645), 0.085 * k, 0.055 * k)                       # shoulders
    neck = S(0.035, 0.68)
    cap(du, ou, S(0.02, 0.64), S(0.05, 0.735), 0.034 * k)                    # neck
    hc = S(0.075, 0.825); hk_ = hk * k
    hcr = rot(hc, neck, -bow)
    ell(du, ou, hcr[0], hcr[1], 0.088 * hk_, 0.103 * hk_, -bow + 0.15)      # head, bowed
    nose = rot((hc[0] + 0.085 * hk_, hc[1] - 0.015 * hk_), neck, -bow)
    ell(du, ou, nose[0], nose[1], 0.018 * hk_, 0.012 * hk_, -bow)            # nose
    chin = rot((hc[0] + 0.045 * hk_, hc[1] - 0.08 * hk_), neck, -bow)
    ell(du, ou, chin[0], chin[1], 0.035 * hk_, 0.03 * hk_)
    if bun:
        b = rot((hc[0] - 0.085 * hk_, hc[1] + 0.035 * hk_), neck, -bow); ell(du, ou, b[0], b[1], 0.05 * hk_, 0.045 * hk_)
    if girl: pass
    sh, el, ha = S(0.02, 0.625), S(0.045, 0.42), S(0.245, 0.30)
    arm = None
    if arm_sep:                                 # the near arm on two cards of its own: upper arm at the shoulder, forearm at the elbow
        ua, da, oa = canvas(-0.06 * k, 0.12 * k, 0.36 * k, 0.70 * k)
        cap(da, oa, sh, el, 0.042 * k, 0.036 * k)
        finish(ua, blur=7).save(OUT / ("sil_%s_uarm.png" % tag))
        fa, df, of = canvas(-0.01 * k, 0.32 * k, 0.24 * k, 0.47 * k)
        cap(df, of, el, ha, 0.034 * k, 0.028 * k); ell(df, of, ha[0] + 0.02 * k, ha[1], 0.045 * k, 0.022 * k, -0.4)
        finish(fa, blur=7).save(OUT / ("sil_%s_farm.png" % tag))
    else:
        cap(du, ou, sh, el, 0.042 * k, 0.036 * k); cap(du, ou, el, ha, 0.034 * k, 0.028 * k)   # arm, hand on the lap
        ell(du, ou, ha[0] + 0.02 * k, ha[1], 0.045 * k, 0.022 * k, -0.4)
    lo, up = finish(lo), finish(up)
    lo.save(OUT / ("sil_%s_lo.png" % tag)); up.save(OUT / ("sil_%s_up.png" % tag))
    m = {"lo": {"x0": -0.32 * k, "x1": 0.56 * k, "z0": -0.02 * k, "z1": 0.36 * k},
         "up": {"x0": -0.30 * k, "x1": 0.45 * k, "z0": 0.06 * k, "z1": 1.12 * k}, "hip": hip}
    if arm_sep:
        m["uarm"] = {"x0": -0.06 * k, "x1": 0.12 * k, "z0": 0.36 * k, "z1": 0.70 * k}; m["sh"] = sh
        m["farm"] = {"x0": -0.01 * k, "x1": 0.32 * k, "z0": 0.24 * k, "z1": 0.47 * k}; m["el"] = el
    return m

def hand():
    """a hand holding a calligraphy brush upright (shots 1 and 28; only its shadow is seen). Brush frame: the handle runs
    along +z from the tip at z = 0, the hand and forearm reach out along +x."""
    b = {"x0": -0.04, "x1": 0.22, "z0": 0.06, "z1": 0.48}
    im, d, o = canvas(b["x0"], b["x1"], b["z0"], b["z1"])
    cap(d, o, (0.07, 0.19), (0.17, 0.47), 0.027, 0.034)                     # forearm
    ell(d, o, 0.060, 0.175, 0.030, 0.026, 0.9)                              # wrist
    ell(d, o, 0.040, 0.140, 0.042, 0.036, 0.5)                              # back of the hand
    for k, (z0, z1) in enumerate(((0.128, 0.112), (0.112, 0.097), (0.097, 0.084))):   # three fingers curled round the handle
        cap(d, o, (0.045 - 0.004 * k, z0), (0.003, z1), 0.0095 - 0.0008 * k, 0.0085 - 0.0008 * k)
    cap(d, o, (0.035, 0.155), (-0.010, 0.128), 0.010, 0.0085)               # index finger over the front of the handle
    cap(d, o, (0.022, 0.168), (-0.014, 0.150), 0.011, 0.009)                # thumb
    finish(im, blur=4).save(OUT / "sil_hand.png")
    return b


meta = {"mother": person("mother", 1.0, 1.0, bow=0.42, bun=True, arm_sep=True), "boy": person("boy", 0.66, 1.28, bow=0.15),
        "hand": hand()}
(OUT / "sil.json").write_text(json.dumps(meta, indent=1))
if "--preview" in sys.argv:
    av = sys.argv[sys.argv.index("--preview") + 1:]; outp = av[0]; L = [float(v) for v in av[1:4]] + [0.0, 0.0, 0.0]; BX = L[2] or 0.40                   # the two on one sheet as the paper would show them: her at -0.22 facing +x, him at 0.07 facing -x
    W = Image.new("L", (1400, 1100), 235); o = (-0.75, 1.15)
    for tag, x, flip, lean in (("mother", -0.22, False, L[0]), ("boy", BX, True, L[1])):
        m = meta[tag]
        for part in ("lo", "up"):
            im = Image.open(OUT / ("sil_%s_%s.png" % (tag, part))); b = m[part]
            if part == "up":                  # lean about the hip: rotate the image about the pivot pixel
                hx, hz = m["hip"]; px = (hx - b["x0"]) * PX; pz = (b["z1"] - hz) * PX
                im = im.rotate(math.degrees(lean), center=(px, pz), resample=Image.BICUBIC)
            if flip: im = im.transpose(Image.FLIP_LEFT_RIGHT)
            x0 = (x - b["x1"]) if flip else (x + b["x0"])
            W.paste(0, (int((x0 - o[0]) * PX * 0.75 / 0.75), int((o[1] - b["z1"]) * PX)), im)
    W.resize((700, 550)).save(outp)
