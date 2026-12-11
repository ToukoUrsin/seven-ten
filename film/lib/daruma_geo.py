"""daruma_geo.py: the daruma's shape and the paint layout, pure numpy (used by gen_tex.py and by the
Blender scenes on the farm, so texture and mesh always agree).

Body of revolution around +Z, bottom pole at the origin. The bottom is a sphere of radius R whose centre is at z = R;
the clay weight puts the centre of mass d below that centre (okiagari.py). Azimuth A = 0 is the face (-Y); A > 0 is
the viewer's right (+X). Texture space: u = (A + pi) / 2pi, v = z / H. Paint is laid out in arc-length coordinates
S = A * r(z) so circles stay round on the surface.
"""
import math
import numpy as np

R = 0.051          # body half-width (m); the bottom is a flattened superellipse (weighted base)
H = 0.118          # height (m)
D_COM = 0.021      # centre of mass below the sphere centre
P_LO = 2.7         # bottom superellipse exponent (2 = sphere; higher = flatter, heavier-looking base)
R_ROCK = 0.085     # effective rocking radius of the flattened bottom (for okiagari.py)
# face oval (arc-length half-width FA, half-height FB, centre height FZ)
# the paint was laid out at face centre FZ0 and is scaled by FS about it, then moved to FZ (Takasaki faces are big)
# Takasaki faces are a wide rounded-rectangle window (superellipse, exponent FP), set high on the body
FZ0, FSX, FSY = 0.0815, 1.20, 0.87
FS = math.sqrt(FSX * FSY)          # brush widths
FZ, FA, FB, FP = 0.0735, 0.0335 * FSX, 0.0275 * FSY, 3.2
# eyes: centre height, half spacing, radius (arc length)
EZ, EX, ER = FZ + (0.0850 - FZ0) * FSY, 0.0133 * FSX, 0.0080


def face_xf(s, z):
    """paint coordinates of the face layout (strokes, cheek scrolls) to the scaled face."""
    return s * FSX, FZ + (z - FZ0) * FSY


def face_e(S, Z):
    """1 on the face window's edge, 0 at its centre (rounded rectangle)."""
    return ((np.abs(S) / FA) ** FP + (np.abs(Z - FZ) / FB) ** FP) ** (1.0 / FP)


# the silhouette, read off Takasaki daruma photographs: a small flat contact disc, the body widest a third of the way up,
# a heavy round belly, the head narrowing into a rounded crown (a bell / rounded pear, not an egg)
_PZ = np.array([0.000, 0.0015, 0.0045, 0.0075, 0.0110, 0.0140, 0.0200, 0.0290, 0.0420, 0.0560, 0.0720, 0.0860, 0.0980, 0.1070, 0.1130, 0.1165, 0.1180])
_PR = np.array([0.000, 0.0160, 0.0270, 0.0315, 0.0330, 0.0332, 0.0395, 0.0462, 0.0505, 0.0512, 0.0498, 0.0466, 0.0418, 0.0350, 0.0262, 0.0152, 0.000])   # a rounded foot, broad shoulders (Takasaki)


def _catmull(zq):
    zq = np.clip(zq, 0, H)
    t = np.interp(zq, _PZ, np.arange(len(_PZ), dtype=float))
    i = np.clip(np.floor(t).astype(int), 0, len(_PZ) - 2); u = t - i
    P = np.concatenate([[_PR[0]], _PR, [_PR[-1]]])
    p0, p1, p2, p3 = P[i], P[i + 1], P[i + 2], P[i + 3]
    return 0.5 * ((2 * p1) + (-p0 + p2) * u + (2 * p0 - 5 * p1 + 4 * p2 - p3) * u ** 2 + (-p0 + 3 * p1 - 3 * p2 + p3) * u ** 3)


def _cr(P, t):
    i = np.clip(np.floor(t).astype(int), 0, len(P) - 2); u = t - i
    Q = np.concatenate([[2 * P[0] - P[1]], P, [2 * P[-1] - P[-2]]])
    p0, p1, p2, p3 = Q[i], Q[i + 1], Q[i + 2], Q[i + 3]
    return 0.5 * ((2 * p1) + (-p0 + p2) * u + (2 * p0 - 5 * p1 + 4 * p2 - p3) * u ** 2 + (-p0 + 3 * p1 - 3 * p2 + p3) * u ** 3)


# the outline as one parametric curve (z(t), r(t)): no slope kinks at the control points, so no shading bands
_T = np.linspace(0, len(_PZ) - 1, 6000)
_TZ = np.maximum.accumulate(_cr(_PZ, _T)); _TR = np.clip(_cr(_PR, _T), 0, None)


def prof(z):
    """radius at height z (body of revolution before the face plane)."""
    z = np.clip(np.asarray(z, float), 0, H)
    return np.interp(z, _TZ, _TR)


FACE_D = 0.93      # the face is a flattened plane at this fraction of the radius at the face centre


def face_recess(S, Z, A):
    fe = face_e(S, Z)
    return 0.0020 * np.clip((1.0 - fe) / 0.30, 0, 1) ** 1.0 * (np.abs(A) < 1.4)      # a shallow painted dish, not a cut window


def lumps(A, Z):
    """papier-mache unevenness (m): the slow waves of the mould plus hand-pressed lumps a centimetre or two across."""
    g = np.random.default_rng(91); X3, Y3, Z3 = np.cos(A), np.sin(A), (Z - H / 2) / (H / 2)
    hl = np.zeros_like(A)
    for _ in range(28):
        k = g.normal(0, 1, 3); k /= np.linalg.norm(k); f = g.uniform(5.0, 11.0)
        hl += np.sin(f * (k[0] * X3 + k[1] * Y3 + k[2] * Z3) + g.uniform(0, 6.28)) / 28 ** 0.5
    return 0.00020 * hl + 0.00011 * (np.sin(7 * A + 3 * Z / H) * np.sin(11 * Z / H + 1.3) + 0.6 * np.sin(13 * A - 5.0 * Z / H + 2)
                      + 0.4 * np.sin(23 * A + 17 * Z / H + 0.4))


def grid(NU=320, NZ=200):
    zs = H * (0.5 - 0.5 * np.cos(np.linspace(0, math.pi, NZ)))
    az = np.linspace(-math.pi, math.pi, NU + 1)
    Z, A = np.meshgrid(zs, az, indexing="ij")
    Rr = prof(Z)
    S = A * Rr
    pole = np.clip((Rr - 0.006) / 0.020, 0, 1) ** 2 * np.clip((Z - 0.016) / 0.010, 0, 1)   # no lumps near the poles or on the turned foot
    Rd = np.clip(Rr - face_recess(S, Z, A) + lumps(A, Z) * pole, 0, None)
    # the face plane: the paper face is pressed flat, a soft ridge where the red lacquer laps over it
    fe = face_e(S, Z)
    w = np.clip((1.10 - fe) / 0.20, 0, 1) * (np.cos(A) > 0.2)
    dplane = FACE_D * float(prof(FZ)) * (1 + 0.10 * ((Z - FZ) / FB) ** 2)
    Rp = dplane / np.maximum(np.cos(A), 0.2)
    k = 0.0040
    smin = -k * np.log(np.exp(-Rd / k) + np.exp(-Rp / k))
    Rd = Rd * (1 - w) + np.minimum(Rd, smin) * w
    X = Rd * np.sin(A); Y = -Rd * np.cos(A)
    V = np.stack([X, Y, Z], -1).reshape(-1, 3)
    UV = np.stack([(A + math.pi) / (2 * math.pi), np.clip(Z / H, 0.0008, 0.9992)], -1).reshape(-1, 2)   # keep off the wrap rows
    W = NU + 1
    # rings 0 and NZ-1 collapse to the poles: replace them by one pole vertex each and triangle fans (no pinched shading)
    F = [(i * W + j, i * W + j + 1, (i + 1) * W + j + 1, (i + 1) * W + j) for i in range(1, NZ - 2) for j in range(NU)]
    nb, nt_ = len(V), len(V) + 1
    V = np.vstack([V, [[0.0, 0.0, 0.0], [0.0, 0.0, float(zs[-1])]]])
    UV = np.vstack([UV, [[0.5, 0.0008], [0.5, 0.9992]]])   # not exactly 0/1: a repeating texture would blend in the other pole's colour
    F += [(nb, W + j + 1, W + j) for j in range(NU)]
    F += [((NZ - 2) * W + j, (NZ - 2) * W + j + 1, nt_) for j in range(NU)]
    return V, F, UV
