"""props.py: photoreal shoes and slippers for the genkan of "7:10" (Blender 5.2, Cycles, numpy only).

    import props as Pr
    Pr.sneaker("kid_R", 16.0, (0.1, 0.5, 0), -math.pi / 2, stripe=(0.62, 0.05, 0.04), wear=0.3)
    Pr.sneaker_pair("kid", 16.0, (0.1, 0.5, 0), -math.pi / 2, kicked=True)
    Pr.leather_shoe("dad_R", 27.0, (0.4, 0.7, 0), -math.pi / 2, wear=0.2)      # black derby (color="brown" too)
    Pr.pumps("mum_R", 23.5, (-0.4, 0.5, 0), -math.pi / 2)
    Pr.slipper("guest", (0.05, 0.06, 0.12), 26.0, (0, 1.3, 0.21), math.pi / 2, dust=0.2)
    Pr.slipper_pair("guest", (0.05, 0.06, 0.12), (0, 1.3, 0.21), math.pi / 2, size_cm=26.0)
    Pr.slipper("hall", (0.19, 0.065, 0.022), 25.0, loc, yaw, material="vinyl")        # PU leatherette surippa
    Pr.leather_pair("dad", 27.0, loc, yaw, color="black"); Pr.pumps_pair("mum", 23.5, loc, yaw)
    every *_pair(..., kicked=True) leaves the right one lying on its side, ahead and turned; every single builder takes
    tilt=(rx, ry) (a starting attitude; the shoe then rolls onto a stable rest on its hull) and side="L" / "R".

Every builder returns a root Empty with its origin on the floor (z = loc.z) under the middle of the footprint, toes along
+X before yaw. A child Empty "<name>_pose" carries any tilt; the meshes hang under it. Each mesh is closed (manifold
shells), in metres, and the lowest point touches the floor (a tilted or kicked-over shoe is settled onto its hull).

How the shoes are made: a shoe last (a smooth closed surface: superellipse cross-sections along the foot, toe spring,
heel, instep) is the pattern block. Every upper part (quarters, toe cap, eyestay, stripe, heel counter, tongue) is a
region of the last cut by a distance field drawn in pattern coordinates (length along the foot x, arc length Q round
the instep from the top line, height above the feather line), clipped exactly on that curve, then given its own
thickness with rounded cut edges, so the parts overlap like sewn leather and canvas. Stitches are real thread
geometry on iso-lines of the same fields; laces, the collar roll and piping are swept tubes; soles are lofted rings.
Textures: Poly Haven CC0 maps in film/tex/ph (see film/tex/LICENSES.md), mapped by the pattern coordinates.
"""
import math, pathlib
import numpy as np
import bpy
from mathutils import Vector, Matrix, Euler

HERE = pathlib.Path(__file__).resolve().parent
FILM = HERE.parent
PH = FILM / "tex" / "ph"
PI = math.pi
_MIRROR = [False]           # build the left shoe as the mirror image of the right


# ============================================================================ small maths
def _sm(x):
    x = np.clip(x, 0.0, 1.0); return x * x * (3 - 2 * x)


def _circ(x):
    """quarter circle 0..1 -> 0..1 (rounded edge profile)."""
    x = np.clip(x, 0.0, 1.0); return np.sqrt(np.clip(1 - (1 - x) ** 2, 0, 1))


def _tab(xs, ys):
    xs = np.asarray(xs, float); ys = np.asarray(ys, float)
    return lambda s: np.interp(s, xs, ys)


def _cap(s, a, b):
    """1 in the middle, round (circular) fall to 0 at s=0 over a and at s=1 over b."""
    return _circ(np.asarray(s, float) / a) * _circ((1 - np.asarray(s, float)) / b)


def r_and(a, b, r):
    """intersection of two inside-positive distance fields, corner rounded with radius r."""
    a, b = -np.asarray(a, float), -np.asarray(b, float)
    u = np.maximum(r + a, 0); v = np.maximum(r + b, 0)
    return -(np.minimum(-r, np.maximum(a, b)) + np.sqrt(u * u + v * v))


def r_or(a, b, r):
    a, b = -np.asarray(a, float), -np.asarray(b, float)
    u = np.maximum(r - a, 0); v = np.maximum(r - b, 0)
    return -(np.maximum(r, np.minimum(a, b)) - np.sqrt(u * u + v * v))


def _norm(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


# ============================================================================ mesh plumbing
def _weld(V, F, tol=2e-7):
    """merge coincident vertices; drop degenerate faces. Returns V2, F2, index map old->new."""
    key = np.round(np.asarray(V) / tol).astype(np.int64)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    inv = inv.ravel()
    V2 = np.asarray(V)[first]
    F2 = []
    keep = []
    for fi, f in enumerate(F):
        g = [int(inv[i]) for i in f]
        h = [g[0]]
        for x in g[1:]:
            if x != h[-1]: h.append(x)
        if len(h) > 1 and h[-1] == h[0]: h.pop()
        if len(h) >= 3 and len(set(h)) == len(h):
            F2.append(h); keep.append(fi)
    return V2, F2, inv, first, np.array(keep, int)


def _obj(name, V, F, mats=(), fmat=None, uv=None, attrs=None, sharp=None, parent=None, weld=True):
    """mesh object from V (n,3) and polygon list F. fmat per-face material index, uv per-vertex (n,2),
    attrs {name: per-vertex float array}. Mirrors in Y when building a left shoe."""
    V = np.asarray(V, float).copy()
    F = [list(f) for f in F]
    if _MIRROR[0]:
        V[:, 1] *= -1; F = [f[::-1] for f in F]
    fm = None if fmat is None else np.asarray(fmat, int)
    if weld:
        V, F, inv, first, keep = _weld(V, F)
        if fm is not None: fm = fm[keep]
        if uv is not None: uv = np.asarray(uv, float)[first]
        if attrs: attrs = {k: np.asarray(a, float)[first] for k, a in attrs.items()}
    used = np.zeros(len(V), bool)
    for f in F: used[f] = True
    if not used.all():
        rm = -np.ones(len(V), int); rm[used] = np.arange(used.sum())
        V = V[used]; F = [[int(rm[i]) for i in f] for f in F]
        if uv is not None: uv = np.asarray(uv, float)[used]
        if attrs: attrs = {k: np.asarray(a, float)[used] for k, a in attrs.items()}
    me = bpy.data.meshes.new(name)
    me.vertices.add(len(V)); me.vertices.foreach_set("co", V.astype(np.float32).ravel())
    tot = np.array([len(f) for f in F], np.int32)
    start = np.concatenate([[0], np.cumsum(tot)[:-1]]).astype(np.int32)
    flat = np.concatenate([np.asarray(f, np.int32) for f in F]) if F else np.zeros(0, np.int32)
    me.loops.add(len(flat)); me.loops.foreach_set("vertex_index", flat)
    me.polygons.add(len(F)); me.polygons.foreach_set("loop_start", start); me.polygons.foreach_set("loop_total", tot)
    me.update(calc_edges=True)
    for m in mats: me.materials.append(m)
    if fm is not None and len(fm): me.polygons.foreach_set("material_index", fm.astype(np.int32))
    if uv is not None:
        lay = me.uv_layers.new(name="UVMap")
        lay.data.foreach_set("uv", np.asarray(uv, np.float32)[flat].ravel())
    for k, a in (attrs or {}).items():
        at = me.attributes.new(k, "FLOAT", "POINT"); at.data.foreach_set("value", np.asarray(a, np.float32))
    me.shade_smooth()
    if sharp is not None: me.set_sharp_from_angle(angle=math.radians(sharp))
    o = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(o)
    if parent is not None: o.parent = parent
    return o


def _orient_outward(V, F):
    """flip all faces when the signed volume is negative (closed mesh)."""
    V = np.asarray(V, float)
    tri = np.array([(f[0], f[i], f[i + 1]) for f in F for i in range(1, len(f) - 1)])
    a, b, c = V[tri[:, 0]], V[tri[:, 1]], V[tri[:, 2]]
    vol = np.einsum("ij,ij->", a, np.cross(b, c))
    return F if vol > 0 else [list(f)[::-1] for f in F]


def _loops_of(F):
    """boundary loops (lists of vertex ids) of a polygon soup with consistent winding."""
    E = {}
    for f in F:
        for i in range(len(f)):
            E[(f[i], f[(i + 1) % len(f)])] = 1
    nxt = {}
    for (a, b) in E:
        if (b, a) not in E: nxt[a] = b
    loops, seen = [], set()
    for a in list(nxt):
        if a in seen: continue
        lp = [a]; seen.add(a); c = nxt[a]
        while c != a and c in nxt and c not in seen:
            lp.append(c); seen.add(c); c = nxt[c]
        loops.append(lp)
    return loops


# ============================================================================ exact clipping of a param grid
def _clip(G):
    """Keep the part of a regular (nS, nT) grid where G > 0, cut exactly on G = 0 (linear along grid edges).
    Returns P2 (m, 2) fractional grid coords, faces (outward winding for a Last), iso (m,) bool (on the cut)."""
    G = np.where(np.abs(G) < 1e-10, 1e-10, G)
    nS, nT = G.shape
    ins = G > 0
    q = (ins[:-1, :-1].astype(int) + ins[1:, :-1] + ins[1:, 1:] + ins[:-1, 1:])
    vid = lambda i, j: i * nT + j
    ii, jj = np.nonzero(q == 4)
    faces = np.stack([vid(ii, jj), vid(ii, jj + 1), vid(ii + 1, jj + 1), vid(ii + 1, jj)], 1).tolist()
    extra, ext = {}, []
    pi_, pj_ = np.nonzero((q > 0) & (q < 4))
    for i, j in zip(pi_.tolist(), pj_.tolist()):
        cs = ((i, j), (i, j + 1), (i + 1, j + 1), (i + 1, j))
        poly = []
        for k in range(4):
            c0, c1 = cs[k], cs[(k + 1) % 4]
            g0, g1 = G[c0], G[c1]
            if g0 > 0: poly.append(vid(*c0))
            if (g0 > 0) != (g1 > 0):
                a, b = vid(*c0), vid(*c1)
                key = (a, b) if a < b else (b, a)
                if key not in extra:
                    t = g0 / (g0 - g1)
                    extra[key] = nS * nT + len(ext)
                    ext.append((c0[0] + t * (c1[0] - c0[0]), c0[1] + t * (c1[1] - c0[1])))
                poly.append(extra[key])
        if len(poly) >= 3: faces.append(poly)
    I, J = np.meshgrid(np.arange(nS), np.arange(nT), indexing="ij")
    P2 = np.concatenate([np.stack([I.ravel(), J.ravel()], 1).astype(float), np.asarray(ext, float).reshape(-1, 2)])
    iso = np.zeros(len(P2), bool); iso[nS * nT:] = True
    used = np.zeros(len(P2), bool)
    for f in faces: used[f] = True
    remap = -np.ones(len(P2), int); remap[used] = np.arange(used.sum())
    faces = [[int(remap[v]) for v in f] for f in faces]
    return P2[used], faces, iso[used]


def _bil(A, fi, fj):
    """bilinear sample of grid array A (nS, nT[, k]) at fractional indices."""
    nS, nT = A.shape[:2]
    i0 = np.clip(np.floor(fi).astype(int), 0, nS - 2); j0 = np.clip(np.floor(fj).astype(int), 0, nT - 2)
    u = np.clip(fi - i0, 0, 1); v = np.clip(fj - j0, 0, 1)
    if A.ndim == 3: u = u[:, None]; v = v[:, None]
    return ((1 - u) * (1 - v) * A[i0, j0] + u * (1 - v) * A[i0 + 1, j0] + u * v * A[i0 + 1, j0 + 1] + (1 - u) * v * A[i0, j0 + 1])


# ============================================================================ the last
class Last:
    """A shoe last (or any foot-shaped body): cross-sections along s in [0,1] (heel -> toe), angle t: 0 = medial
    feather line, pi/2 = top, pi = lateral feather line, (pi, 2pi) = the bottom. Profiles are callables of s.
      x = x0 + s*Lt,  y = c + w*sign(cos t)|cos t|^(2/n),  z = zb + H*|sin t|^(2/m) (top) / zb - Hb*|sin t|^(2/mb)."""
    def __init__(self, Lt, x0, c, w, zb, H, Hb, n, m, mb=10.0, rake=None, toe=None):
        """toe=(b, p): the top profile rounds down to the feather line over the last b of the length (no flat
        vertical front at the toe tip)."""
        self.Lt, self.x0 = Lt, x0
        self.H_raw = H
        if toe is not None:
            H0, (tb, tp_) = H, toe
            H = lambda s: H0(s) * _circ((1 - np.asarray(s, float)) / tb) ** tp_
        self.c, self.w, self.zb, self.H, self.Hb, self.n, self.m, self.mb = c, w, zb, H, Hb, n, m, mb
        self.rake = rake
        self._g = {}

    def eval(self, s, t):
        s = np.asarray(s, float); t = np.asarray(t, float)
        ct, st = np.cos(t), np.sin(t)
        y = self.c(s) + self.w(s) * np.sign(ct) * np.abs(ct) ** (2.0 / self.n(s))
        up = np.abs(st) ** (2.0 / self.m(s))
        z = np.where(st >= 0, self.zb(s) + self.H(s) * up, self.zb(s) - self.Hb(s) * np.abs(st) ** (2.0 / self.mb))
        x = self.x0 + s * self.Lt
        if self.rake is not None: x = x + self.rake(s, np.where(st >= 0, up, 0.0))
        return np.stack([x, y, z], -1)

    def normal(self, s, t):
        s = np.clip(np.asarray(s, float), 3e-4, 1 - 3e-4); t = np.asarray(t, float); h = 1e-4
        ds = self.eval(s + h, t) - self.eval(s - h, t)
        dt = self.eval(s, t + h) - self.eval(s, t - h)
        N = np.cross(dt, ds)
        l = np.linalg.norm(N, axis=-1, keepdims=True)
        N = N / np.maximum(l, 1e-14)
        bad = l[..., 0] < 1e-14
        if np.any(bad):
            fb = np.zeros_like(N); fb[..., 0] = np.where(np.asarray(s) > 0.5, 1.0, -1.0)
            N = np.where(bad[..., None], fb, N)
        return N

    def grid(self, nS, nT, t0=0.0, t1=PI):
        """fields on a regular (s, t) grid: P, S, T, Q (signed arc length from the top line, + lateral), Z (height
        above the feather line), D (arc length up from the feather line), X (x)."""
        key = (nS, nT, t0, t1)
        if key in self._g: return self._g[key]
        S = np.linspace(0, 1, nS); T = np.linspace(t0, t1, nT)
        SS, TT = np.meshgrid(S, T, indexing="ij")
        P = self.eval(SS, TT)
        seg = np.linalg.norm(np.diff(P, axis=1), axis=-1)
        cum = np.concatenate([np.zeros((nS, 1)), np.cumsum(seg, 1)], 1)
        tm = 0.5 * (t0 + t1)
        mid = np.array([np.interp(tm, T, cum[i]) for i in range(nS)])
        g = dict(nS=nS, nT=nT, t0=t0, t1=t1, S=SS, T=TT, P=P, Q=cum - mid[:, None],
                 Z=P[..., 2] - self.zb(SS), D=np.minimum(cum, cum[:, -1:] - cum), X=P[..., 0], Zf=P[..., 2])
        self._g[key] = g
        return g

    def at(self, gr, fi, fj):
        s = fi / (gr["nS"] - 1); t = gr["t0"] + fj / (gr["nT"] - 1) * (gr["t1"] - gr["t0"])
        return s, t

    def theta_of(self, s, Q, gr):
        """t on the top half for given s and signed arc length Q (vectorised over points)."""
        s = np.atleast_1d(np.asarray(s, float)); Q = np.atleast_1d(np.asarray(Q, float))
        fi = s * (gr["nS"] - 1); i0 = np.clip(np.floor(fi).astype(int), 0, gr["nS"] - 2); u = fi - i0
        T = gr["T"][0]
        out = np.empty_like(s)
        for k in range(len(s)):
            a = np.interp(Q[k], gr["Q"][i0[k]], T); b = np.interp(Q[k], gr["Q"][i0[k] + 1], T)
            out[k] = a * (1 - u[k]) + b * u[k]
        return out


def _fields_at(gr, fi, fj):
    return {k: _bil(gr[k], fi, fj) for k in ("S", "Q", "Z", "D", "X", "Zf")}


# ============================================================================ panels cut from a last
def _panel(name, last, gr, G, off, thick, mats, round_r=0.0025, edge_min=0.55, lift=None, uvscale=1.0,
           parent=None, attrs_fn=None, sharp=70, inner_off=None):
    """A part of the upper: the last's region G > 0, from off to off + thick along the outward normal (metres), cut
    edges rounded over round_r. lift(fields) adds a per-vertex outward offset. Material slots: 0 face, 1 back, 2 edge."""
    P2, faces, iso = _clip(G)
    s, t = last.at(gr, P2[:, 0], P2[:, 1])
    P = last.eval(s, t); N = last.normal(s, t)
    fl = _fields_at(gr, P2[:, 0], P2[:, 1])
    gv = np.where(iso, 0.0, _bil(G, P2[:, 0], P2[:, 1]))
    prof = edge_min + (1 - edge_min) * _circ(gv / max(round_r, 1e-6))
    ex = lift(fl) if lift is not None else 0.0
    o_in = off + ex if inner_off is None else inner_off(fl) + ex
    top = P + N * (off + ex + thick * prof)[:, None]
    bot = P + N * np.broadcast_to(o_in, s.shape)[:, None]
    n = len(P)
    # weld the param soup first (poles, seam) on the base surface so the shell closes there
    _, Fw, inv, first, keep = _weld(P, faces)
    F_top = [[int(first[v]) for v in f] for f in Fw]
    loops = _loops_of(F_top)
    F = list(F_top) + [[v + n for v in f[::-1]] for f in F_top]
    fm = [0] * len(F_top) + [1] * len(F_top)
    for lp in loops:
        for i in range(len(lp)):
            a, b = lp[i], lp[(i + 1) % len(lp)]
            F.append([b, a, a + n, b + n]); fm.append(2)
    V = np.concatenate([top, bot])
    uv = np.concatenate([np.stack([fl["X"], fl["Q"]], 1)] * 2) * uvscale
    at = {"edge": np.concatenate([gv, gv]), "zrel": np.concatenate([fl["Z"], fl["Z"]]),
          "sx": np.concatenate([fl["S"], fl["S"]])}
    if attrs_fn: at.update({k: np.concatenate([a, a]) for k, a in attrs_fn(fl).items()})
    return _obj(name, V, F, mats, fm, uv, at, sharp=sharp, parent=parent)


def _iso_runs(last, gr, G, level=0.0):
    """the curve G = level on the last as runs of (s, t) points (only points on the cut, in order)."""
    P2, faces, iso = _clip(G - level)
    s, t = last.at(gr, P2[:, 0], P2[:, 1])
    P = last.eval(s, t)
    _, Fw, inv, first, keep = _weld(P, faces)
    F = [[int(first[v]) for v in f] for f in Fw]
    runs = []
    for lp in _loops_of(F):
        lp = np.array(lp)
        ok = iso[lp]
        if ok.all():
            runs.append((np.append(s[lp], s[lp[0]]), np.append(t[lp], t[lp[0]]), True)); continue
        # rotate so the loop starts at a break, then split
        k0 = int(np.argmin(ok)); lp = np.roll(lp, -k0); ok = iso[lp]
        cur = []
        for v, o in zip(lp, ok):
            if o: cur.append(v)
            elif cur:
                if len(cur) > 2: runs.append((s[cur], t[cur], False))
                cur = []
        if len(cur) > 2: runs.append((s[cur], t[cur], False))
    return runs


def _resample(P, step):
    d = np.linalg.norm(np.diff(P, axis=0), axis=1); L = np.concatenate([[0], np.cumsum(d)])
    if L[-1] < step: return P[[0, -1]], L[-1]
    u = np.linspace(0, L[-1], max(2, int(L[-1] / step) + 1))
    return np.stack([np.interp(u, L, P[:, k]) for k in range(3)], 1), L[-1]


# ============================================================================ tubes, stitches, rings
def _tube(name, pts, ups, r_side, r_up, mats=(), nseg=12, cap=True, closed=False, parent=None, uvlen=1.0, smooth_n=0):
    """sweep an ellipse along pts (n,3); ups (n,3) = the 'up' direction (surface normal); radii scalar or (n,)."""
    P = np.asarray(pts, float); U = np.asarray(ups, float)
    for _ in range(smooth_n):
        P[1:-1] = 0.25 * P[:-2] + 0.5 * P[1:-1] + 0.25 * P[2:]
    n = len(P)
    T = np.gradient(P, axis=0) if not closed else (np.roll(P, -1, 0) - np.roll(P, 1, 0))
    T = _norm(T)
    Sd = _norm(np.cross(T, U)); Up = np.cross(Sd, T)
    rs = np.broadcast_to(np.asarray(r_side, float), (n,)); ru = np.broadcast_to(np.asarray(r_up, float), (n,))
    ph = np.linspace(0, 2 * PI, nseg, endpoint=False)
    V = (P[:, None, :] + Sd[:, None, :] * (rs[:, None] * np.cos(ph))[..., None]
         + Up[:, None, :] * (ru[:, None] * np.sin(ph))[..., None]).reshape(-1, 3)
    F = []
    m = n if closed else n - 1
    for i in range(m):
        i2 = (i + 1) % n
        for j in range(nseg):
            j2 = (j + 1) % nseg
            F.append([i * nseg + j, i * nseg + j2, i2 * nseg + j2, i2 * nseg + j])
    L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    uv = np.stack([np.repeat(L, nseg) * uvlen, np.tile(ph / (2 * PI), n)], 1)
    if cap and not closed:
        V = np.concatenate([V, P[:1] - T[:1] * 0.2 * min(rs[0], ru[0]), P[-1:] + T[-1:] * 0.2 * min(rs[-1], ru[-1])])
        c0, c1 = len(V) - 2, len(V) - 1
        for j in range(nseg):
            j2 = (j + 1) % nseg
            F.append([c0, j2, j]); F.append([c1, (n - 1) * nseg + j, (n - 1) * nseg + j2])
        uv = np.concatenate([uv, [[0, 0], [L[-1] * uvlen, 0]]])
    F = _orient_outward(V, F)
    return _obj(name, V, F, mats, None, uv, None, parent=parent)


def _stitch_geo(paths, pitch, r, sink=0.35, frac=0.70):
    """thread stitches along paths [(pts (n,3), normals (n,3)), ...]: one squashed capsule per stitch."""
    nu, nv = 6, 8
    a = np.linspace(-1, 1, nu)
    ph = np.linspace(0, 2 * PI, nv, endpoint=False)
    rad = np.sqrt(np.clip(1 - a ** 2, 0, 1)) ** 0.8
    tmpl = np.stack([np.repeat(a, nv), (rad[:, None] * np.cos(ph)).ravel(), (rad[:, None] * np.sin(ph)).ravel()], 1)
    tf = []
    for i in range(nu - 1):
        for j in range(nv):
            j2 = (j + 1) % nv
            tf.append([i * nv + j, i * nv + j2, (i + 1) * nv + j2, (i + 1) * nv + j])
    tf = np.array(tf)
    Vs, Fs, k = [], [], 0
    for pts, nrm in paths:
        if len(pts) < 2: continue
        P, Ltot = _resample(pts, pitch)
        if len(P) < 2: continue
        Nn = np.stack([np.interp(np.linspace(0, 1, len(P)), np.linspace(0, 1, len(nrm)), nrm[:, c]) for c in range(3)], 1)
        Nn = _norm(Nn)
        A, B = P[:-1], P[1:]
        mid = 0.5 * (A + B); d = B - A; ln = np.linalg.norm(d, axis=1)
        ax = d / np.maximum(ln, 1e-9)[:, None]
        nn = _norm(Nn[:-1] - ax * np.sum(Nn[:-1] * ax, 1)[:, None])
        sd = np.cross(nn, ax)
        hl = 0.5 * ln * frac
        c = mid + nn * (r * (1 - 2 * sink))
        loc = tmpl[None] * np.stack([hl, np.full_like(hl, r), np.full_like(hl, r * 0.8)], 1)[:, None, :]
        V = c[:, None, :] + loc[..., 0:1] * ax[:, None] + loc[..., 1:2] * sd[:, None] + loc[..., 2:3] * nn[:, None]
        m = len(c)
        Vs.append(V.reshape(-1, 3)); Fs.append((tf[None] + (k + np.arange(m) * len(tmpl))[:, None, None]).reshape(-1, 4))
        k += m * len(tmpl)
    if not Vs: return None, None
    return np.concatenate(Vs), np.concatenate(Fs)


def _ring_loft(rings, closed_ends=True):
    """faces between consecutive closed rings (each (nL,3)), rings stacked in order."""
    nL = len(rings[0]); F = []
    for r in range(len(rings) - 1):
        for i in range(nL):
            i2 = (i + 1) % nL
            F.append([r * nL + i, r * nL + i2, (r + 1) * nL + i2, (r + 1) * nL + i])
    return np.concatenate(rings), F


# ============================================================================ materials
class _NT:
    """tiny node-tree builder."""
    def __init__(self, name):
        self.m = bpy.data.materials.new(name); self.m.use_nodes = True
        self.t = self.m.node_tree; self.t.nodes.clear()
        self.out = self.n("ShaderNodeOutputMaterial")
        self._tc = None

    def n(self, typ, **kw):
        nd = self.t.nodes.new(typ)
        for k, v in kw.items():
            if k in nd.inputs: nd.inputs[k].default_value = v
            else: setattr(nd, k, v)
        return nd

    def l(self, a, b): self.t.links.new(a, b)

    def put(self, sock, x):
        if isinstance(x, (int, float)): sock.default_value = x
        elif isinstance(x, tuple): sock.default_value = x if len(x) == len(sock.default_value) else (*x, 1.0)
        else: self.l(x, sock)

    def tc(self):
        if self._tc is None: self._tc = self.n("ShaderNodeTexCoord")
        return self._tc

    def math(self, op, a, b=0.0, c=None, clamp=False):
        nd = self.n("ShaderNodeMath", operation=op); nd.use_clamp = clamp
        self.put(nd.inputs[0], a); self.put(nd.inputs[1], b)
        if c is not None: self.put(nd.inputs[2], c)
        return nd.outputs[0]

    def vm(self, op, a, b=None, s=None):
        nd = self.n("ShaderNodeVectorMath", operation=op)
        self.put(nd.inputs[0], a)
        if b is not None: self.put(nd.inputs[1], b)
        if s is not None: self.put(nd.inputs["Scale"], s)
        return nd.outputs[1] if op in ("DOT_PRODUCT", "LENGTH", "DISTANCE") else nd.outputs[0]

    def mix(self, fac, a, b, blend="MIX"):
        nd = self.n("ShaderNodeMix", data_type="RGBA", blend_type=blend)
        self.put(nd.inputs[0], fac); self.put(nd.inputs[6], a); self.put(nd.inputs[7], b)
        return nd.outputs[2]

    def mixf(self, fac, a, b):
        nd = self.n("ShaderNodeMix", data_type="FLOAT")
        self.put(nd.inputs[0], fac); self.put(nd.inputs[2], a); self.put(nd.inputs[3], b)
        return nd.outputs[0]

    def mrange(self, x, a, b, c, d, clamp=True, interp="LINEAR"):
        nd = self.n("ShaderNodeMapRange", interpolation_type=interp); nd.clamp = clamp
        self.put(nd.inputs[0], x)
        for i, v in zip((1, 2, 3, 4), (a, b, c, d)): self.put(nd.inputs[i], v)
        return nd.outputs[0]

    def attr(self, name):
        return self.n("ShaderNodeAttribute", attribute_name=name).outputs["Fac"]

    def sep(self, v):
        nd = self.n("ShaderNodeSeparateXYZ"); self.put(nd.inputs[0], v); return nd.outputs

    def noise(self, vec, scale, detail=3.0, rough=0.55, out="Fac"):
        nd = self.n("ShaderNodeTexNoise"); self.put(nd.inputs["Vector"], vec)
        nd.inputs["Scale"].default_value = scale; nd.inputs["Detail"].default_value = detail
        nd.inputs["Roughness"].default_value = rough
        return nd.outputs[out]

    def vor(self, vec, scale, out="Distance", feature="F1", rand=1.0):
        nd = self.n("ShaderNodeTexVoronoi", feature=feature); self.put(nd.inputs["Vector"], vec)
        nd.inputs["Scale"].default_value = scale; nd.inputs["Randomness"].default_value = rand
        return nd.outputs[out]

    def img(self, path, vec, noncolor=True):
        nd = self.n("ShaderNodeTexImage"); nd.image = bpy.data.images.load(str(path), check_existing=True)
        if noncolor: nd.image.colorspace_settings.name = "Non-Color"
        nd.interpolation = "Cubic"; self.put(nd.inputs["Vector"], vec)
        return nd

    def uv(self, scale=1.0, rot=0.0):
        v = self.tc().outputs["UV"]
        if rot:
            m = self.n("ShaderNodeMapping"); self.l(v, m.inputs[0]); m.inputs["Rotation"].default_value = (0, 0, rot)
            v = m.outputs[0]
        return self.vm("SCALE", v, s=scale) if scale != 1.0 else v

    def obj(self):
        return self.tc().outputs["Object"]

    def bump(self, h, strength, dist, normal=None):
        b = self.n("ShaderNodeBump"); b.inputs["Strength"].default_value = strength; b.inputs["Distance"].default_value = dist
        self.put(b.inputs["Height"], h)
        if normal is not None: self.l(normal, b.inputs["Normal"])
        return b.outputs[0]

    def normalmap(self, path, vec, strength):
        im = self.img(path, vec, True)
        nm = self.n("ShaderNodeNormalMap"); nm.uv_map = "UVMap"; nm.inputs["Strength"].default_value = strength
        self.l(im.outputs["Color"], nm.inputs["Color"])
        return nm.outputs[0]

    def bsdf(self, **kw):
        p = self.n("ShaderNodeBsdfPrincipled")
        for k, v in kw.items(): self.put(p.inputs[k], v)
        self.l(p.outputs[0], self.out.inputs[0])
        return p


_MC = {}


def _cached(key, fn):
    if key in _MC and _MC[key].name in bpy.data.materials: return _MC[key]
    m = fn(); _MC[key] = m; return m


def _lum(c, f):
    return tuple(max(0.0, min(1.0, x * f)) for x in c[:3])


def _grime(t, base, z, wear, mud, lo=0.004, hi=0.05, seed=0.0):
    """dirt near the floor (shoe-local height z), mud splashes; returns (colour, rough_add, mud_mask)."""
    o = t.obj()
    nz = t.noise(t.vm("ADD", o, (seed, seed * 2, 0)), 60.0, 4.0, 0.6)
    low = t.math("SUBTRACT", 1.0, t.mrange(t.math("ADD", z, t.math("MULTIPLY", nz, 0.012)), lo, hi, 0, 1))
    dirt = t.math("MULTIPLY", low, wear * 0.75)
    c = t.mix(dirt, base, (0.30, 0.26, 0.21), "MULTIPLY")
    c = t.mix(t.math("MULTIPLY", t.mrange(nz, 0.45, 0.70, 0, 1), wear * 0.25), c, (0.42, 0.38, 0.32))
    mm = None
    if mud > 0:
        sp = t.vor(t.vm("ADD", o, (seed, 0, 0)), 260.0, "Distance")
        dots = t.math("LESS_THAN", t.math("ADD", sp, t.math("MULTIPLY", t.noise(o, 400.0, 2.0), 0.15)), 0.20)
        lowm = t.math("SUBTRACT", 1.0, t.mrange(t.math("ADD", z, t.math("MULTIPLY", t.noise(o, 25.0, 3.0), 0.03)), 0.006, 0.045, 0, 1))
        film = t.math("GREATER_THAN", t.math("MULTIPLY", lowm, t.noise(o, 90.0, 5.0, 0.65)), 1.05 - 0.75 * mud)
        dotm = t.math("MULTIPLY", dots, t.math("MULTIPLY", lowm, min(1.0, mud * 1.6)))
        mm = t.math("MAXIMUM", film, dotm)
        mc = t.mix(t.noise(o, 300.0, 2.0), (0.16, 0.115, 0.075), (0.26, 0.20, 0.14))
        c = t.mix(mm, c, mc)
    return c, dirt, mm


def m_canvas(name, color, wear=0.0, mud=0.0, crease=True, tile=0.12, seed=0.0, pitch=0.00075):
    """cotton duck canvas: a procedural plain weave (thread pitch in metres, on the panel UVs which are metres)
    over Poly Haven rough_linen for slubs and irregularity, soft cloth undulation, flex creases across the vamp."""
    def mk():
        t = _NT(name)
        uvm = t.uv(1.0)
        uv = t.uv(1.0 / tile)
        nrm = t.normalmap(PH / "rough_linen" / "nor.jpg", uv, 0.8)
        o0 = t.obj()
        # plain weave: warp along u, weft along v, alternating over/under
        s2 = t.sep(t.vm("SCALE", uvm, s=1.0 / pitch))
        a, b = s2[0], s2[1]
        fa, fb = t.math("FRACT", a), t.math("FRACT", b)
        par = t.math("MODULO", t.math("ADD", t.math("FLOOR", a), t.math("FLOOR", b)), 2.0)
        par = t.math("ABSOLUTE", par)
        warp = t.math("POWER", t.math("SINE", t.math("MULTIPLY", fb, PI)), 0.6)
        weft = t.math("POWER", t.math("SINE", t.math("MULTIPLY", fa, PI)), 0.6)
        h = t.mixf(par, weft, warp)
        # soft cloth undulation (the canvas never lies perfectly on the last)
        und = t.noise(t.vm("ADD", o0, (seed, seed, 0)), 70.0, 3.0, 0.5)
        nrm = t.bump(und, 0.30, 0.0015, nrm)
        nrm = t.bump(h, 0.55, 0.00022, nrm)
        dif = t.img(PH / "rough_linen" / "diff.jpg", uv, False)
        bw = t.n("ShaderNodeRGBToBW"); t.l(dif.outputs["Color"], bw.inputs[0])
        rim = t.img(PH / "rough_linen" / "rough.jpg", uv, True)
        weave = t.mrange(bw.outputs[0], 0.05, 0.45, 0.80, 1.06, clamp=False)
        weave = t.math("MULTIPLY", weave, t.mrange(h, 0.0, 1.0, 0.80, 1.0))
        cw = t.n("ShaderNodeCombineColor")
        for i in range(3): t.l(weave, cw.inputs[i])
        col = t.mix(1.0, (*color[:3], 1), cw.outputs[0], "MULTIPLY")
        var = t.noise(t.obj(), 35.0, 3.0)
        col = t.mix(t.math("MULTIPLY", t.mrange(var, 0.3, 0.7, 0, 1), 0.18), col, _lum(color, 0.84))
        z = t.sep(t.obj())[2]
        col, dirt, mm = _grime(t, col, z, wear, mud, seed=seed)
        rough = t.mrange(rim.outputs["Color"], 0.2, 0.9, 0.78, 0.97)
        if mm is not None: rough = t.mixf(mm, rough, 0.97)
        n_out = nrm
        if crease:
            sx = t.attr("sx")
            band = t.math("MULTIPLY", t.mrange(sx, 0.60, 0.66, 0, 1), t.mrange(sx, 0.77, 0.71, 0, 1))
            w = t.n("ShaderNodeTexWave", wave_type="BANDS", bands_direction="X")
            w.inputs["Scale"].default_value = 80.0; w.inputs["Distortion"].default_value = 9.0
            w.inputs["Detail"].default_value = 2.0; w.inputs["Detail Scale"].default_value = 0.8
            t.l(t.vm("ADD", uvm, (seed * 0.37, 0, 0)), w.inputs["Vector"])
            msk = t.mrange(t.noise(t.vm("ADD", t.vm("SCALE", uvm, s=1.0), (seed, 0, 0)), 45.0, 2.0), 0.42, 0.62, 0, 1)
            band = t.math("MULTIPLY", band, msk)
            hc = t.math("MULTIPLY", t.math("POWER", w.outputs["Fac"], 4.0), t.math("MULTIPLY", band, 0.25 + 0.75 * wear))
            n_out = t.bump(hc, 0.7, 0.0015, nrm)
        t.bsdf(**{"Base Color": col, "Roughness": rough, "Normal": n_out, "Sheen Weight": 0.5, "Sheen Roughness": 0.5,
                  "Sheen Tint": (1, 1, 1, 1), "Specular IOR Level": 0.3})
        return t.m
    return _cached(("canvas", name, tuple(color), wear, mud, tile, crease), mk)


def m_leather(name, color, rough=0.42, coat=0.0, wear=0.0, mud=0.0, tile=0.16, nstr=0.55, polish=None, seed=0.0,
              crease=False, edge_dark=0.0):
    """smooth leather (Poly Haven leather_white grain). polish: (x_lo, x_hi) shoe-local x band that is buffed."""
    def mk():
        t = _NT(name)
        uv = t.uv(1.0 / tile)
        nrm = t.normalmap(PH / "leather_white" / "nor.jpg", uv, nstr)
        rim = t.img(PH / "leather_white" / "rough.jpg", uv, True)
        o = t.obj(); z = t.sep(o)[2]; x = t.sep(o)[0]
        var = t.noise(o, 22.0, 4.0)
        col = t.mix(t.math("MULTIPLY", t.mrange(var, 0.3, 0.7, 0, 1), 0.18), (*color[:3], 1), _lum(color, 0.80))
        if edge_dark:
            e = t.attr("edge")
            col = t.mix(t.math("MULTIPLY", t.mrange(e, 0.0, 0.0015, 1, 0), edge_dark), col, _lum(color, 0.55))
        r = t.mrange(rim.outputs["Color"], 0.2, 0.9, rough - 0.12, rough + 0.12)
        cw = coat
        if polish is not None:
            pm = t.mrange(x, polish[0], polish[1], 0, 1, interp="SMOOTHSTEP")
            r = t.mixf(pm, r, max(0.06, rough * 0.35))
            cw = t.mixf(pm, coat, min(1.0, coat + 0.5))
        if wear > 0:
            sc = t.noise(t.vm("ADD", o, (seed, 0, 0)), 140.0, 6.0, 0.7)
            scuff = t.math("MULTIPLY", t.mrange(sc, 0.62, 0.72, 0, 1), wear)
            col = t.mix(scuff, col, _lum(color, 1.6) if sum(color) < 1.2 else _lum(color, 0.7))
            r = t.mixf(scuff, r, 0.75)
        col, dirt, mm = _grime(t, col, z, wear, mud, seed=seed)
        n_out = nrm
        if crease:
            sx = t.attr("sx")
            band = t.math("MULTIPLY", t.mrange(sx, 0.60, 0.65, 0, 1), t.mrange(sx, 0.75, 0.70, 0, 1))
            w = t.n("ShaderNodeTexWave", wave_type="BANDS", bands_direction="X")
            w.inputs["Scale"].default_value = 60.0; w.inputs["Distortion"].default_value = 8.0
            w.inputs["Detail"].default_value = 2.0; w.inputs["Detail Scale"].default_value = 0.8
            t.l(t.vm("ADD", t.uv(1.0), (seed * 0.37, 0, 0)), w.inputs["Vector"])
            msk = t.mrange(t.noise(t.vm("ADD", t.uv(1.0), (seed, 0, 0)), 40.0, 2.0), 0.40, 0.60, 0, 1)
            h = t.math("MULTIPLY", t.math("POWER", w.outputs["Fac"], 5.0), t.math("MULTIPLY", t.math("MULTIPLY", band, msk), 0.2 + 0.8 * wear))
            n_out = t.bump(h, 0.8, 0.0012, nrm)
        kw = {"Base Color": col, "Roughness": r, "Normal": n_out, "Coat Weight": cw, "Coat Roughness": 0.12,
              "Specular IOR Level": 0.5}
        if mm is not None: kw["Roughness"] = t.mixf(mm, r, 0.95)
        t.bsdf(**kw)
        return t.m
    return _cached(("leather", name, tuple(color), rough, coat, wear, mud, polish, edge_dark), mk)


def m_rubber(name, color, wear=0.0, mud=0.0, rib=True, line=None, tread=True, sss=0.12, rough=0.55):
    """vulcanised rubber: fine ribbing on the sidewall (attr wall_v), a foxing line, tread on the bottom (attr tread)."""
    def mk():
        t = _NT(name)
        o = t.obj(); xyz = t.sep(o); z = xyz[2]
        wv = t.attr("wall_v"); tr = t.attr("tread")
        var = t.noise(o, 50.0, 4.0)
        col = t.mix(t.math("MULTIPLY", t.mrange(var, 0.3, 0.7, 0, 1), 0.12), (*color[:3], 1), _lum(color, 0.86))
        if line is not None:
            lm = t.math("MULTIPLY", t.mrange(wv, line[0] - 0.012, line[0], 0, 1), t.mrange(wv, line[1], line[1] + 0.012, 1, 0))
            col = t.mix(lm, col, (*line[2], 1))
        h = 0.0
        if rib:
            rb = t.math("SINE", t.math("MULTIPLY", z, 2 * PI / 0.0011))
            rm = t.math("MULTIPLY", t.mrange(wv, 0.10, 0.16, 0, 1), t.mrange(wv, 0.50, 0.44, 0, 1))
            h = t.math("MULTIPLY", t.math("MULTIPLY", rb, rm), 0.5)
        if tread:
            x, y = xyz[0], xyz[1]
            zig = t.math("ABSOLUTE", t.math("SUBTRACT", t.math("FRACT", t.math("MULTIPLY", y, 1 / 0.009)), 0.5))
            ph_ = t.math("ADD", t.math("MULTIPLY", x, 1 / 0.0042), t.math("MULTIPLY", zig, 1.6))
            fr_ = t.math("FRACT", ph_)
            g = t.math("MULTIPLY", t.mrange(fr_, 0.36, 0.44, 0, 1), t.mrange(fr_, 0.92, 0.98, 1, 0))
            edge = t.mrange(t.attr("tread_e"), 0.0, 0.004, 0, 1)
            gt = t.math("MULTIPLY", t.math("MULTIPLY", g, tr), edge)
            h = t.math("ADD", h, gt)
            # grime packed into the grooves, lugs scuffed lighter
            groove = t.math("MULTIPLY", t.math("SUBTRACT", 1.0, g), t.math("MULTIPLY", tr, edge))
            col = t.mix(t.math("MULTIPLY", groove, 0.35 + 0.4 * wear), col, (0.20, 0.18, 0.15), "MULTIPLY")
        col, dirt, mm = _grime(t, col, z, wear * 1.3, mud, lo=0.002, hi=0.03, seed=3.0)
        bott = t.math("MULTIPLY", tr, 0.75 + 0.25 * wear)
        floor_dirt = t.mrange(t.noise(o, 35.0, 5.0, 0.7), 0.3, 0.7, 0.0, 1.0)
        dirty = tuple(c * 0.55 for c in color[:3])
        col = t.mix(bott, col, t.mix(floor_dirt, _lum(dirty, 0.85), (0.24, 0.21, 0.17)))
        nb = t.bump(h, 0.9, 0.0009)
        nb = t.bump(t.noise(o, 900.0, 2.0), 0.12, 0.00015, nb)
        kw = {"Base Color": col, "Roughness": t.mrange(var, 0.2, 0.8, rough - 0.08, rough + 0.12), "Normal": nb,
              "Subsurface Weight": sss, "Subsurface Radius": (1.0, 0.7, 0.5), "Subsurface Scale": 0.0015,
              "Specular IOR Level": 0.45}
        if mm is not None: kw["Roughness"] = t.mixf(mm, kw["Roughness"], 0.95)
        t.bsdf(**kw)
        return t.m
    return _cached(("rubber", name, tuple(color), wear, mud, rib, line, tread), mk)


def m_lace(name, color, wear=0.0, flat=True):
    def mk():
        t = _NT(name)
        uv = t.uv(1.0)
        s = t.sep(uv)
        a = t.math("SINE", t.math("ADD", t.math("MULTIPLY", s[0], 2 * PI / 0.0011), t.math("MULTIPLY", s[1], 2 * PI * 6)))
        b = t.math("SINE", t.math("SUBTRACT", t.math("MULTIPLY", s[0], 2 * PI / 0.0011), t.math("MULTIPLY", s[1], 2 * PI * 6)))
        h = t.math("MAXIMUM", a, b)
        nb = t.bump(h, 0.5, 0.0003)
        o = t.obj()
        col = t.mix(t.math("MULTIPLY", t.noise(o, 80.0, 3.0), 0.25 + 0.5 * wear), (*color[:3], 1), _lum(color, 0.72 - 0.2 * wear))
        t.bsdf(**{"Base Color": col, "Roughness": 0.85, "Normal": nb, "Sheen Weight": 0.6, "Sheen Roughness": 0.35,
                  "Specular IOR Level": 0.3})
        return t.m
    return _cached(("lace", name, tuple(color), wear), mk)


def m_plain(name, color, rough=0.5, metal=0.0, coat=0.0, sheen=0.0, spec=0.5, noise=0.0, bumpn=0.0):
    def mk():
        t = _NT(name)
        o = t.obj()
        col = (*color[:3], 1)
        if noise: col = t.mix(t.math("MULTIPLY", t.noise(o, 300.0, 3.0), noise), col, _lum(color, 0.6))
        kw = {"Base Color": col, "Roughness": rough, "Metallic": metal, "Coat Weight": coat, "Sheen Weight": sheen,
              "Specular IOR Level": spec}
        if bumpn: kw["Normal"] = t.bump(t.noise(o, 1500.0, 2.0), bumpn, 0.0001)
        t.bsdf(**kw)
        return t.m
    return _cached(("plain", name, tuple(color), rough, metal, coat, sheen, noise), mk)


_PH_SIZE = {"terry_cloth": 0.365, "velour_velvet": 0.28}      # metres one Poly Haven texture spans (true scale)


def m_fabric(name, color, kind="velour", dust=0.0, tile=None, seed=0.0, wear=0.0, crease=0.0, L=0.27, fade=0.0, lint=0.0,
             rot=0.0, sheen=0.8, rub0=0.0):
    """slipper fabric: kind 'velour' (Poly Haven velour_velvet) or 'ph:<id>' (any downloaded Poly Haven fabric), at true
    scale (tile = metres per texture repeat, default the scan's own size), offset per seed so a pair never matches.
    Reads the per-vertex attributes the slipper writes: dent (pile crushed by heel and ball), rub (worn edges, fold
    crowns, toe), lnt (where lint and dust collect), crv (crease valleys), crr (crease ridges).
    wear: crushed pile darker, flatter and a little glossy in the dents. crease: valleys shaded and ridges rubbed paler.
    fade: rubbed areas lose colour (navy -> grey-blue). lint: grey fibres and pills in folds and seams."""
    def mk():
        t = _NT(name)
        tx = kind[3:] if kind.startswith("ph:") else "velour_velvet"
        tl = tile or _PH_SIZE.get(tx, 0.27)
        uv = t.vm("ADD", t.uv(1.0 / tl, rot), ((seed * 0.377) % 1.0, (seed * 0.613) % 1.0, 0.0))
        o = t.obj()
        dent, rub, lnt = t.attr("dent"), t.attr("rub"), t.attr("lnt")
        if rub0 > 0: rub = t.math("MAXIMUM", rub, rub0)            # a part worn all over (the binding)
        crv, crr = t.attr("crv"), t.attr("crr")
        im = t.img(PH / tx / "nor.jpg", uv, True)
        nm = t.n("ShaderNodeNormalMap"); nm.uv_map = "UVMap"; t.l(im.outputs["Color"], nm.inputs["Color"])
        t.put(nm.inputs["Strength"], t.mixf(t.math("MULTIPLY", dent, min(1.0, wear)), 1.4, 0.35))    # crushed pile = flatter
        nrm = nm.outputs[0]
        # pile brushed in patches: the sheen and the pile break up like real fabric
        brush = t.mrange(t.noise(t.vm("ADD", o, (seed, 0, 0)), 70.0, 4.0, 0.65), 0.3, 0.7, 0.0, 1.0)
        nrm = t.bump(brush, 0.06, 0.0004, nrm)
        # pills: small fibre balls where it rubs (bump + paler dots)
        pill = t.mrange(t.vor(t.vm("ADD", o, (seed * 0.31, 0.7, 0)), 420.0), 0.0, 0.16, 1.0, 0.0)
        pill = t.math("MULTIPLY", pill, t.mrange(t.noise(o, 55.0, 2.0), 0.52, 0.68, 0.0, 1.0))
        pill = t.math("MULTIPLY", pill, t.math("MINIMUM", 1.0, t.math("ADD", t.math("MULTIPLY", rub, 1.2), t.math("MULTIPLY", lnt, 0.8))))
        if lint > 0: nrm = t.bump(pill, 0.35 * min(1.0, lint), 0.0003, nrm)
        dif = t.img(PH / tx / "diff.jpg", uv, False)
        bw = t.n("ShaderNodeRGBToBW"); t.l(dif.outputs["Color"], bw.inputs[0])
        rim = t.img(PH / tx / "rough.jpg", uv, True)
        pile = t.mrange(bw.outputs[0], 0.05, 0.35, 0.80, 1.10, clamp=True) if not kind.startswith("ph:") else t.mrange(bw.outputs[0], 0.02, 0.55, 0.55, 1.35, clamp=True)
        cw = t.n("ShaderNodeCombineColor")
        for i in range(3): t.l(pile, cw.inputs[i])
        col = t.mix(1.0, (*color[:3], 1), cw.outputs[0], "MULTIPLY")
        # dye uneven over the piece (washes, sun): low-frequency blotches either way
        blot = t.mrange(t.noise(t.vm("ADD", o, (seed * 1.3, 0, 0)), 9.0, 3.0, 0.6), 0.3, 0.7, 0.0, 1.0)
        col = t.mix(t.math("MULTIPLY", blot, 0.35), col, _lum(color, 1.25))
        col = t.mix(t.math("MULTIPLY", t.math("SUBTRACT", 1.0, blot), 0.25), col, _lum(color, 0.80))
        lum = sum(color[:3]) / 3.0
        if fade > 0:                                 # rubbed pile loses dye: navy -> a dusty grey-blue
            faded = tuple(min(1.0, 0.55 * c * 2.1 + 0.45 * lum * 2.4 + 0.006) for c in color[:3])
            fm = t.math("MULTIPLY", t.math("MINIMUM", 1.0, t.math("ADD", rub, t.math("MULTIPLY", crr, crease))), min(1.0, fade))
            fm = t.math("MULTIPLY", fm, t.mrange(t.noise(t.vm("ADD", o, (seed, 2.1, 0)), 40.0, 4.0, 0.7), 0.3, 0.7, 0.45, 1.0))
            col = t.mix(fm, col, faded)
        if crease > 0:                               # the fold valleys hold shadow and old grime
            col = t.mix(t.math("MULTIPLY", crv, 0.60 * min(1.0, crease)), col, _lum(color, 0.40))
        if wear > 0:                                 # pile crushed flat where heel and ball pressed it: darker, sweat-dulled
            wm = t.math("MULTIPLY", dent, t.mrange(t.noise(t.vm("ADD", o, (seed, 1.7, 0)), 60.0, 3.0, 0.6), 0.3, 0.7, 0.45, 1.0))
            wm = t.math("MULTIPLY", wm, t.mrange(t.noise(t.vm("ADD", o, (seed, 0.4, 0)), 14.0, 2.0, 0.5), 0.3, 0.7, 0.55, 1.0))
            wm = t.math("MULTIPLY", wm, min(1.0, wear))
            col = t.mix(wm, col, tuple(min(1.0, 0.50 * c + 0.004) for c in color[:3]))
        if lint > 0:                                 # grey fibres caught in folds and seams, pills on the rubbed pile
            fib = t.mrange(t.noise(t.vm("ADD", o, (seed, 0, 3.3)), 110.0, 8.0, 0.7), 0.50, 0.70, 0.0, 1.0)
            lm = t.math("MULTIPLY", t.math("MINIMUM", 1.0, t.math("ADD", lnt, t.math("MULTIPLY", crv, 0.7))), fib)
            lm = t.math("MAXIMUM", t.math("MULTIPLY", lm, 0.45 * min(1.0, lint)), t.math("MULTIPLY", pill, 0.18 * min(1.0, lint)))
            col = t.mix(lm, col, (0.13, 0.128, 0.125))                # grey fluff, not white specks
        if dust > 0:
            gn = t.n("ShaderNodeNewGeometry")
            up = t.sep(gn.outputs["Normal"])[2]
            dm = t.math("MULTIPLY", t.mrange(up, 0.2, 0.9, 0, 1), t.mrange(t.noise(t.vm("ADD", o, (seed, 0, 0)), 30.0, 5.0, 0.7), 0.35, 0.75, 0.25, 1.0))
            dm = t.math("MULTIPLY", dm, min(1.0, dust))
            col = t.mix(t.math("MULTIPLY", dm, 0.30), col, (0.30, 0.29, 0.27))
        tint = tuple(min(1.0, c * 1.8 + 0.04) for c in color[:3])
        rgh = t.mrange(rim.outputs["Color"], 0.2, 0.9, 0.80, 0.98)
        shw = t.math("MULTIPLY", t.mrange(brush, 0.0, 1.0, 0.65, 1.0), sheen * (1.0 - 0.3 * min(1.0, dust)))
        spec = 0.14
        if wear > 0:                                 # matted pile: a dull sweat gloss instead of the pile's sheen
            dm2 = t.math("MULTIPLY", dent, min(1.0, wear))
            rgh = t.mixf(dm2, rgh, 0.55); shw = t.mixf(dm2, shw, 0.12); spec = t.mixf(dm2, 0.14, 0.40)
        t.bsdf(**{"Base Color": col, "Roughness": rgh, "Normal": nrm,
                  "Sheen Weight": shw, "Sheen Roughness": 0.42, "Sheen Tint": (*tint, 1),
                  "Specular IOR Level": spec})
        return t.m
    return _cached(("fabric", name, tuple(color), kind, dust, tile, seed, wear, crease, fade, lint, rot, sheen, rub0), mk)


def m_vinyl(name, color, dust=0.0, seed=0.0, rough=0.48):
    """PU / vinyl leatherette (embossed grain, a soft clear coat)."""
    def mk():
        t = _NT(name)
        uv = t.uv(1.0 / 0.035)
        nrm = t.normalmap(PH / "leather_white" / "nor.jpg", uv, 1.4)
        o = t.obj()
        col = t.mix(t.math("MULTIPLY", t.mrange(t.noise(o, 25.0, 3.0), 0.3, 0.7, 0, 1), 0.10), (*color[:3], 1), _lum(color, 0.85))
        r = rough
        if dust > 0:
            gn = t.n("ShaderNodeNewGeometry")
            up = t.sep(gn.outputs["Normal"])[2]
            dm = t.math("MULTIPLY", t.mrange(up, 0.2, 0.9, 0, 1), t.mrange(t.noise(t.vm("ADD", o, (seed, 0, 0)), 30.0, 5.0, 0.7), 0.35, 0.75, 0.25, 1.0))
            dm = t.math("MULTIPLY", dm, min(1.0, dust))
            col = t.mix(t.math("MULTIPLY", dm, 0.8), col, (0.46, 0.44, 0.40))
            r = t.mixf(dm, rough, 0.9)
        t.bsdf(**{"Base Color": col, "Roughness": r, "Normal": nrm, "Coat Weight": 0.25, "Coat Roughness": 0.25,
                  "Specular IOR Level": 0.5})
        return t.m
    return _cached(("vinyl", name, tuple(color), dust, rough), mk)


# ============================================================================ roots, settling, solids
def _root(name, loc, yaw):
    root = bpy.data.objects.new(name, None); bpy.context.scene.collection.objects.link(root)
    root.empty_display_size = 0.05
    root.location = loc; root.rotation_euler = (0.0, 0.0, yaw)
    pose = bpy.data.objects.new(name + "_pose", None); bpy.context.scene.collection.objects.link(pose)
    pose.empty_display_size = 0.03; pose.parent = root
    return root, pose


def _mesh_pts(objs, step=1):
    out = []
    for o in objs:
        if o.type != "MESH": continue
        n = len(o.data.vertices); a = np.empty(n * 3, np.float32); o.data.vertices.foreach_get("co", a)
        out.append(a.reshape(-1, 3)[::step])
    return np.concatenate(out).astype(float)


def _settle(pose, tilt=(0.0, 0.0), sink=0.0003, search=True):
    """rest the pose on the floor: no tilt = the sole on the floor; a tilt is the starting attitude of a shoe that
    then rolls (local search of the lowest centre of mass) onto a stable support on its hull."""
    objs = [c for c in pose.children_recursive if c.type == "MESH"]
    V = _mesh_pts(objs)
    com = V.mean(0)
    def rot(rx, ry):
        return np.array(Euler((rx, ry, 0.0), "XYZ").to_matrix())
    def h(rx, ry):
        R = rot(rx, ry); W = V @ R.T; c = R @ com
        return c[2] - W[:, 2].min(), -W[:, 2].min()
    rx, ry = tilt
    if search and (abs(rx) > 1e-6 or abs(ry) > 1e-6):
        best = h(rx, ry)[0]; st = 0.12
        while st > 0.002:
            moved = False
            for dx, dy in ((st, 0), (-st, 0), (0, st), (0, -st)):
                v = h(rx + dx, ry + dy)[0]
                if v < best - 1e-7: best, rx, ry, moved = v, rx + dx, ry + dy, True; break
            if not moved: st *= 0.5
    pose.rotation_euler = (rx, ry, 0.0)
    pose.location = (0.0, 0.0, h(rx, ry)[1] - sink)
    return rx, ry


def _plan_loop(last, nP=110, t_med=0.0, t_lat=PI):
    """the feather line as a closed plan loop: s values, t values, xyz points, outward plan normals."""
    u = 0.5 - 0.5 * np.cos(np.linspace(0, PI, nP))
    s_l = np.concatenate([u, u[-2:0:-1]])
    t_l = np.concatenate([np.full(nP, t_med), np.full(nP - 2, t_lat)])
    P = last.eval(s_l, t_l)
    B = P[:, :2]
    Tn = np.roll(B, -1, 0) - np.roll(B, 1, 0)
    area = 0.5 * np.sum(B[:, 0] * np.roll(B[:, 1], -1) - np.roll(B[:, 0], -1) * B[:, 1])
    nrm = np.stack([Tn[:, 1], -Tn[:, 0]], 1) if area > 0 else np.stack([-Tn[:, 1], Tn[:, 0]], 1)
    return s_l, t_l, P, _norm(nrm)


def _loft_solid(name, B, nrm, spine, rings, top_z, bot_z, mats, ring_mat, fill_mats=(0, 0), J=6, ring_attrs=None,
                parent=None, sharp=50):
    """closed solid from plan rings: rings [(d (nL,), z (nL,)), ...] = horizontal offset from the plan loop B along
    its outward normal and height, from the top fill edge round to the bottom fill edge. The first ring is capped by
    rings shrinking to the spine at top_z(x, y), the last by a fill at bot_z(x, y)."""
    nL = len(B)
    R = [np.column_stack([B + nrm * d[:, None], z]) for d, z in rings]
    def fill(r0, zf, j):
        f = 1 - j / J
        xy = spine + f * (r0[:, :2] - spine)
        return np.column_stack([xy, zf(xy[:, 0], xy[:, 1])])
    tops = [fill(R[0], top_z, j) for j in range(J, 0, -1)]
    bots = [fill(R[-1], bot_z, j) for j in range(1, J + 1)]
    allr = tops + R + bots
    V, F = _ring_loft(allr)
    nb = len(allr) - 1
    fm = []
    for b in range(nb):
        if b < J: m = fill_mats[0]
        elif b < J + len(R) - 1: m = ring_mat[b - J]
        else: m = fill_mats[1]
        fm += [m] * nL
    at = {}
    names = set()
    for ra in (ring_attrs or []): names |= set(ra)
    names |= {"tread", "tread_e"}
    for k in names:
        vals = []
        for i, r in enumerate(allr):
            if i < J: v = 0.0
            elif i < J + len(R): v = (ring_attrs[i - J].get(k, 0.0) if ring_attrs else 0.0)
            else: v = 0.0
            vals.append(np.broadcast_to(np.asarray(v, float), (nL,)))
        at[k] = np.concatenate(vals)
    dist_edge = np.linalg.norm(R[-1][:, :2] - spine, axis=1)
    tr = np.concatenate([np.zeros(nL * (J + len(R) - 1))] + [np.ones(nL)] * (J + 1))
    te = np.concatenate([np.zeros(nL * (J + len(R) - 1))] + [dist_edge * (j / J) for j in range(0, J + 1)])
    at["tread"] = tr; at["tread_e"] = te
    # weld first so spines close, then orient
    # uv: plan (x, y) on the fills, (arc length round the loop, height) on the walls
    arc = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(B, axis=0), axis=1))])
    uvs = []
    for i, r in enumerate(allr):
        if J <= i < J + len(R): uvs.append(np.column_stack([arc, r[:, 2] - rings[i - J][0] * 0.5]))
        else: uvs.append(r[:, :2].copy())
    uvs = np.concatenate(uvs)
    V2, F2, inv, first, keep = _weld(V, F)
    fm2 = np.asarray(fm)[keep]
    F2 = _orient_outward(V2, F2)
    at2 = {k: a[first] for k, a in at.items()}
    return _obj(name, V2, F2, mats, fm2, uvs[first], at2, parent=parent, sharp=sharp, weld=False)


def _ring_geo(centers, normals, R, r, rz=None, nu=14, nv=8):
    """closed tori (eyelets) at centers, axis along normals."""
    rz = r if rz is None else rz
    a = np.linspace(0, 2 * PI, nu, endpoint=False); b = np.linspace(0, 2 * PI, nv, endpoint=False)
    Vs, Fs = [], []
    for k, (c, n) in enumerate(zip(centers, normals)):
        n = n / np.linalg.norm(n)
        e1 = _norm(np.cross(n, [0.0, 0.0, 1.0] if abs(n[2]) < 0.9 else [1.0, 0.0, 0.0])); e2 = np.cross(n, e1)
        ring = (c + (R + r * np.cos(b))[None, :, None] * (np.cos(a)[:, None, None] * e1 + np.sin(a)[:, None, None] * e2)
                + (rz * np.sin(b))[None, :, None] * n)
        Vs.append(ring.reshape(-1, 3))
        base = k * nu * nv
        for i in range(nu):
            for j in range(nv):
                Fs.append([base + i * nv + j, base + ((i + 1) % nu) * nv + j, base + ((i + 1) % nu) * nv + (j + 1) % nv,
                           base + i * nv + (j + 1) % nv])
    return np.concatenate(Vs), Fs


def _disc_geo(centers, normals, R, h, nu=16):
    """closed thin cylinders (holes behind eyelets)."""
    a = np.linspace(0, 2 * PI, nu, endpoint=False)
    Vs, Fs = [], []
    for k, (c, n) in enumerate(zip(centers, normals)):
        n = n / np.linalg.norm(n)
        e1 = _norm(np.cross(n, [0.0, 0.0, 1.0] if abs(n[2]) < 0.9 else [1.0, 0.0, 0.0])); e2 = np.cross(n, e1)
        circ = R * (np.cos(a)[:, None] * e1 + np.sin(a)[:, None] * e2)
        V = np.concatenate([c + circ - n * h, c + circ, [c - n * h, c]])
        b = k * (2 * nu + 2)
        for i in range(nu):
            i2 = (i + 1) % nu
            Fs.append([b + i, b + i2, b + nu + i2, b + nu + i])
            Fs.append([b + 2 * nu, b + i2, b + i]); Fs.append([b + 2 * nu + 1, b + nu + i, b + nu + i2])
        Vs.append(V)
    return np.concatenate(Vs), Fs


def _merge_geo(parts):
    V, F, o = [], [], 0
    for v, f in parts:
        V.append(v); F += [[i + o for i in ff] for ff in f]; o += len(v)
    return np.concatenate(V), F


def _lp(k):
    return lambda a, b: a + (b - a) * k


# ============================================================================ sneaker
def _sneaker_last(size_cm):
    k = float(np.clip((23.0 - size_cm) / 9.0, 0, 1)); lp = _lp(k)
    foot = size_cm / 100.0
    Lt = foot + lp(0.010, 0.013)
    ws = [0, .15, .30, .45, .58, .70, .80, .90, 1.0]
    wa = np.array([.104, .104, .100, .105, .135, .158, .160, .156, .150])
    wk = np.array([.118, .118, .116, .122, .150, .172, .178, .180, .180])
    Wt = _tab(ws, (1 - k) * wa + k * wk)
    a_h, b_t = 0.13, lp(0.20, 0.28)
    w = lambda s: Lt * Wt(s) * _cap(s, a_h, b_t)
    c = lambda s: Lt * np.interp(s, [0, .35, .7, 1], [0, 0, .010, lp(.022, .012)])
    hs = [0, .08, .20, .30, .40, .50, .60, .70, .80, .88, .94, .98, 1.0]
    ha = np.array([.31, .33, .345, .34, .305, .255, .205, .162, .134, .115, .097, .075, .050])
    hk = np.array([.33, .35, .37, .36, .33, .285, .240, .200, .172, .155, .136, .110, .078])
    Ht = _tab(hs, (1 - k) * ha + k * hk)
    H = lambda s: Lt * Ht(s)
    plat = lambda s: Lt * np.interp(s, [0, .3, .6, 1], [lp(.066, .085), lp(.062, .080), lp(.050, .066), lp(.047, .062)])
    spring = Lt * lp(0.042, 0.048)
    zf = lambda s: (spring * _sm((np.asarray(s, float) - 0.64) / 0.36) ** 1.4
                    + Lt * 0.010 * np.clip(1 - np.asarray(s, float) / 0.05, 0, 1) ** 2)
    zb = lambda s: zf(s) + plat(s)
    n = lambda s: np.full_like(np.asarray(s, float), lp(2.5, 2.3))
    m = lambda s: np.full_like(np.asarray(s, float), 2.3) + 0.5 * _sm((np.asarray(s, float) - 0.6) / 0.3)
    Hb = lambda s: np.full_like(np.asarray(s, float), 0.003)
    def rake(s, up):
        wt = np.clip(1 - np.asarray(s, float) / 0.22, 0, 1) ** 2
        return Lt * wt * (-0.014 * np.sin(PI * np.clip(up / 0.62, 0, 1)) + 0.030 * np.clip((up - 0.40) / 0.30, 0, 1) ** 2)
    last = Last(Lt, -Lt / 2, c, w, zb, H, Hb, n, m, rake=rake, toe=(0.075, 0.55))
    return last, k, dict(zf=zf, plat=plat)


def _cupsole(name, last, zf_fn, k, mats, parent, rise_tab, margin_tab, insole_h=0.0015):
    Lt = last.Lt
    s_l, t_l, P0, nrm = _plan_loop(last, 110)
    B = P0[:, :2]
    zf = zf_fn(s_l); zb = last.zb(s_l); H = last.H(s_l); w = last.w(s_l); n_ = last.n(s_l); m_ = last.m(s_l)
    def inw(h):
        fr = np.clip(h / np.maximum(H, 1e-6), 0, 0.97)
        st = fr ** (m_ / 2); ct = np.sqrt(np.clip(1 - st ** 2, 0, 1))
        return w * (1 - ct ** (2 / n_))
    rise = np.minimum(Lt * np.interp(s_l, *rise_tab), 0.85 * last.H_raw(s_l))
    mg = Lt * np.interp(s_l, *margin_tab)
    tot = zb + rise - zf
    rings = [(-inw(insole_h) - 0.0015, zb + insole_h),
             (-inw(rise) - 0.0012, zb + rise),
             (-inw(rise + 0.0007) + 0.0017, zb + rise + 0.0007),
             (0.55 * mg - 0.4 * inw(rise), zb + rise - 0.0012),
             (mg * 0.95, zb + rise - 0.0040),
             (mg * 1.03, zb + rise - tot * 0.45),
             (mg, zf + 0.0030),
             (mg - 0.0009, zf + 0.0008),
             (mg - 0.0024, zf)]
    wv = [None, None, 1.0, 1.0] + [np.clip((z - zf) / tot, 0, 1) for d, z in rings[4:]]
    ra = [{"wall_v": (v if v is not None else 0.0)} for v in wv]
    ra[3]["wall_v"] = np.clip((rings[3][1] - zf) / tot, 0, 1)
    sc = lambda x: np.clip((np.asarray(x) - last.x0) / Lt, 0, 1)
    spine_s = np.clip(s_l, 0.10, 0.90)
    spine = np.column_stack([last.x0 + spine_s * Lt, last.c(spine_s)])
    top_z = lambda x, y: last.zb(sc(x)) + insole_h
    bot_z = lambda x, y: zf_fn(sc(x))
    ring_mat = [1, 0, 0, 0, 0, 0, 0, 0]
    return _loft_solid(name, B, nrm, spine, rings, top_z, bot_z, mats, ring_mat, fill_mats=(1, 0), J=6,
                       ring_attrs=ra, parent=parent)


def _lace_path(last, gr, s0, q0, s1, q1, h0, h1, n=36, dip=0.0, over=0.0, dip_len=0.08):
    """points of a lace segment from (s0, Q0) to (s1, Q1), lifted h along the normal; ends dip into eyelets."""
    u = np.linspace(0, 1, n)
    s = s0 + (s1 - s0) * u; Q = q0 + (q1 - q0) * u
    t = last.theta_of(s, Q, gr)
    P = last.eval(s, t); N = last.normal(s, t)
    h = h0 + (h1 - h0) * u
    if dip:
        e0 = _sm(u / dip_len) if dip in (1, 3) else 1.0
        e1 = _sm((1 - u) / dip_len) if dip in (2, 3) else 1.0
        h = h * e0 * e1 - 0.0006 * (1 - e0 * e1)
    h = h + over * np.exp(-((u - 0.5) / 0.2) ** 2)
    return P + N * h[:, None], N


def sneaker(name, size_cm=19.0, loc=(0.0, 0.0, 0.0), yaw=0.0, stripe=(0.62, 0.05, 0.04), base=(0.86, 0.85, 0.82),
            wear=0.0, mud=0.0, laces=True, tilt=(0.0, 0.0), side="R", sole=(0.87, 0.85, 0.79), lace_color=None,
            res=1.0, seed=0.0):
    """a canvas low-top sneaker with leather toe cap, eyestay, heel counter and a coloured side stripe (None = plain),
    a vulcanised rubber cupsole, padded collar, tongue, metal eyelets, laces tied in a bow. size_cm = foot length
    (14 toddler .. 28 adult). side 'R' or 'L'. Returns the root Empty."""
    _MIRROR[0] = (side == "L")
    try:
        root, pose = _root(name, loc, yaw)
        last, k, sp = _sneaker_last(size_cm); lp = _lp(k); Lt = last.Lt
        sc = (Lt / 0.28) ** 0.5
        nS = int(230 * res) | 1; nT = int(171 * res) | 1
        gr = last.grid(nS, nT, 0.0, PI)
        S, Q, Z = gr["S"], gr["Q"], gr["Z"]; aQ = np.abs(Q)
        # ---- the pattern (fractions of the last length)
        tl = _tab([0, .08, .17, .25, .30, .34, .38, .42],
                  np.array([.205, .200, .172, .172, .19, .235, .32, .45]) + k * np.array([.02, .02, .02, .015, .01, 0, 0, 0]))
        g_col = Z - Lt * tl(S)
        qt = lambda s: Lt * np.interp(s, [.2, .35, .46, .58], [.050, .040, .033, .027])
        sfr = lp(.585, .60)
        g_slot = r_and(qt(S) - aQ, (sfr - S) * Lt, float(qt(sfr)) * 0.95)
        g_open = r_or(g_col, g_slot, 0.006)
        wes = Lt * lp(.068, .078)
        G_es = r_and(r_and(-g_open, qt(S) + wes - aQ, 0.004), (sfr + 0.05 - S) * Lt, 0.014)
        G_toe = (S - (lp(.765, .745) + lp(1.7, 1.3) * (Q / Lt) ** 2)) * Lt
        shc = lambda z: np.interp(z / Lt, [0, .10, .22], [lp(.215, .225), .17, .125])
        G_hc0 = (shc(Z) - S) * Lt
        G_hc = r_and(G_hc0, -g_open, 0.0008)
        zc = _tab([.15, .25, .35, .45, .55, .65], [.150, .128, .100, .070, .042, .020])
        hw = Lt * lp(.024, .028)
        G_st = r_and(hw - np.abs(Z - Lt * zc(S)), (lp(.655, .655) - S) * Lt, hw)
        for other in (G_hc0, G_es, G_toe):
            G_st = r_and(G_st, -other - 0.0006, 0.0008)
        G_st = r_and(G_st, -g_open, 0.0008)
        G_tg = r_and(r_and(qt(S) + Lt * 0.030 - aQ, (S - lp(.262, .272)) * Lt, 0.012), (sfr + 0.03 - S) * Lt, 0.010)
        # ---- materials
        lea_c = tuple(min(1.0, c * 1.02 + 0.01) for c in base)
        thread_c = _lum(base, 0.95)
        m_can = m_canvas("snk_canvas", base, wear, mud, seed=seed)
        m_lin = m_canvas("snk_lining", (0.72, 0.71, 0.68), wear * 0.3, 0.0, crease=False)
        m_lea = m_leather("snk_leather", lea_c, rough=0.42, wear=wear, mud=mud, crease=True, edge_dark=0.15, seed=seed)
        m_ins = m_canvas("snk_insole", (0.22, 0.25, 0.32), 0.0, 0.0, crease=False)
        m_rub = m_rubber("snk_rubber", sole, wear, mud, line=(0.78, 0.83, stripe if stripe else (0.05, 0.08, 0.20)))
        m_thr = m_plain("snk_thread", thread_c, rough=0.55, sheen=0.4)
        m_eye = m_plain("snk_eyelet", (0.70, 0.70, 0.68), rough=0.30, metal=1.0, noise=0.2)
        m_hole = m_plain("snk_hole", (0.015, 0.015, 0.015), rough=0.9)
        lc = lace_color or _lum(base, 1.04)
        m_lc = m_lace("snk_lace", lc, wear)
        m_agl = m_plain("snk_aglet", _lum(lc, 0.95), rough=0.18, coat=0.6, spec=0.6)
        parts = {}
        # ---- the upper
        parts["upper"] = _panel(name + "_upper", last, gr, -g_open, -0.0022, 0.0022, [m_can, m_lin, m_can],
                                round_r=0.001, edge_min=0.9, parent=pose)
        parts["toecap"] = _panel(name + "_toecap", last, gr, G_toe, 5e-5, 0.0012, [m_lea, m_lin, m_lea],
                                 round_r=0.0015, edge_min=0.45, parent=pose)
        parts["heel"] = _panel(name + "_heel", last, gr, G_hc, 5e-5, 0.0013, [m_lea, m_lin, m_lea],
                               round_r=0.0015, edge_min=0.45, parent=pose)
        parts["eyestay"] = _panel(name + "_eyestay", last, gr, G_es, 5e-5, 0.0017, [m_lea, m_lin, m_lea],
                                  round_r=0.0015, edge_min=0.45, parent=pose)
        if stripe:
            m_str = m_leather("snk_stripe", stripe, rough=0.40, wear=wear, mud=mud, edge_dark=0.35, seed=seed + 1)
            parts["stripe"] = _panel(name + "_stripe", last, gr, G_st, 5e-5, 0.0012, [m_str, m_lin, m_str],
                                     round_r=0.0015, edge_min=0.45, parent=pose)
        parts["tongue"] = _panel(name + "_tongue", last, gr, G_tg, -0.0050, 0.0044, [m_can, m_lin, m_can],
                                 round_r=0.006, edge_min=0.35, parent=pose,
                                 lift=lambda f: Lt * 0.5 * np.clip(0.36 - f["S"], 0, 1) ** 2)
        # ---- collar roll along the opening, between the eyestays
        runs = _iso_runs(last, gr, g_open, 0.0)
        best = None
        for rs_, rt_, closed in runs:
            fi = rs_ * (nS - 1); fj = rt_ / PI * (nT - 1)
            ok = _bil(G_es, fi, fj) < -0.001
            if ok.all(): seg = [np.arange(len(rs_))]
            else:
                k0 = int(np.argmin(ok)); idx = np.roll(np.arange(len(rs_)), -k0); okr = ok[idx]
                seg, cur = [], []
                for i_, o_ in zip(idx, okr):
                    if o_: cur.append(i_)
                    elif cur: seg.append(np.array(cur)); cur = []
                if cur: seg.append(np.array(cur))
            for sg in seg:
                if best is None or len(sg) > len(best[0]): best = (sg, rs_, rt_)
        if best is not None:
            sg, rs_, rt_ = best
            Pc = last.eval(rs_[sg], rt_[sg]); Nc = last.normal(rs_[sg], rt_[sg])
            Pc, _ = _resample(Pc, 0.0012)
            Nc = _norm(np.stack([np.interp(np.linspace(0, 1, len(Pc)), np.linspace(0, 1, len(sg)), last.normal(rs_[sg], rt_[sg])[:, c]) for c in range(3)], 1))
            for _ in range(4):
                Pc[1:-1] = 0.25 * Pc[:-2] + 0.5 * Pc[1:-1] + 0.25 * Pc[2:]
            Tc = _norm(np.gradient(Pc, axis=0)); E = _norm(np.cross(Nc, Tc))
            if E[:, 2].sum() < 0: E = -E
            rn, re = 0.0042 * sc, 0.0055 * sc
            Ls = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(Pc, axis=0), axis=1))])
            fct = 0.25 + 0.75 * _circ(np.minimum(Ls, Ls[-1] - Ls) / (0.012 * sc))
            C = Pc - Nc * (rn * fct - 0.0020)[:, None] - E * (re * 0.30 * fct)[:, None]
            parts["collar"] = _tube(name + "_collar", C, Nc, re * fct, rn * fct, [m_can], nseg=18, parent=pose, uvlen=1.0)
        # ---- sole
        parts["sole"] = _cupsole(name + "_sole", last, sp["zf"], k, [m_rub, m_ins], pose,
                                 ([0, .25, .55, .80, .92, 1], [lp(.040, .050), lp(.034, .045), lp(.030, .040), lp(.040, .055), lp(.060, .075), lp(.062, .078)]),
                                 ([0, .2, .5, .8, 1], [lp(.013, .016), lp(.011, .014), lp(.010, .013), lp(.012, .015), lp(.014, .018)]))
        # ---- eyelets
        ne = 6 if size_cm >= 22 else (5 if size_cm >= 17.5 else 4)
        se = np.linspace(lp(.385, .39), sfr - lp(.035, .04), ne)
        es_top = 0.0017 + 5e-5
        E = {}
        for sg_ in (-1, 1):
            qe = sg_ * (qt(se) + wes * 0.42)
            te = last.theta_of(se, qe, gr)
            E[sg_] = (qe, last.eval(se, te), last.normal(se, te))
        cen = np.concatenate([E[-1][1] + E[-1][2] * es_top, E[1][1] + E[1][2] * es_top])
        nor = np.concatenate([E[-1][2], E[1][2]])
        Re, re_ = 0.0023 * sc, 0.00075 * sc
        parts["eyelets"] = _obj(name + "_eyelets", *_ring_geo(cen, nor, Re, re_, rz=re_ * 0.7), mats=[m_eye], parent=pose)
        parts["holes"] = _obj(name + "_holes", *_disc_geo(cen + nor * 0.0001, nor, Re * 0.95, 0.0012), mats=[m_hole],
                              parent=pose, sharp=30)
        # ---- laces
        if laces:
            lw, lt = 0.0026 * sc, 0.0007 * sc
            h0 = es_top + lt * 0.8 + 0.0003
            segs = [(se[-1], E[-1][0][-1], se[-1], E[1][0][-1], 0.0)]
            for i in range(ne - 1, 0, -1):
                segs.append((se[i], E[1][0][i], se[i - 1], E[-1][0][i - 1], lt * 1.3))
                segs.append((se[i], E[-1][0][i], se[i - 1], E[1][0][i - 1], 0.0))
            pieces = []
            for (s0, q0, s1, q1, ov) in segs:
                pts, nn = _lace_path(last, gr, s0, q0, s1, q1, h0, h0, 40, dip=3, over=ov)
                pieces.append((pts, nn))
            sK = se[0] - 0.014
            hK = h0 + lt * 2.5
            for sg_ in (-1, 1):
                pts, nn = _lace_path(last, gr, se[0], E[sg_][0][0], sK, 0.0, h0, hK, 20, dip=1)
                pieces.append((pts, nn))
            Vl, Fl = [], []
            for i, (pts, nn) in enumerate(pieces):
                o = _tube(name + "_lace%02d" % i, pts, nn, lw, lt, [m_lc], nseg=10, parent=pose, uvlen=1.0)
            # the bow: two loops and two tails, draped on the shoe
            qa = Lt * lp(.15, .13)
            for sg_, lean in ((-1, 1.0), (1, -0.4)):
                ph = np.linspace(0, 2 * PI, 70)
                qq = sg_ * qa * (1 - np.cos(ph)) / 2
                ss = sK + 0.035 * np.sin(ph) + lean * 0.05 * (1 - np.cos(ph)) / 2
                t_ = last.theta_of(ss, qq, gr)
                P = last.eval(ss, t_); N = last.normal(ss, t_)
                hh = hK + lt * 1.5 + 0.0015 * np.sin(ph / 2) ** 2 + 0.0012 * np.abs(np.sin(ph))
                pts = P + N * hh[:, None]
                _tube(name + "_loop%d" % (sg_ + 1), pts, N, lw, lt, [m_lc], nseg=10, parent=pose, smooth_n=2)
            for sg_, ds in ((-1, 0.07), (1, 0.10)):
                u = np.linspace(0, 1, 40)
                qq = sg_ * Lt * (0.03 + 0.21 * u)
                ss = sK + ds * u ** 1.2
                t_ = last.theta_of(ss, qq, gr)
                P = last.eval(ss, t_); N = last.normal(ss, t_)
                hh = hK + lt * 2.0 - 0.002 * u
                pts = P + N * hh[:, None]
                _tube(name + "_tail%d" % (sg_ + 1), pts, N, lw, lt, [m_lc], nseg=10, parent=pose, smooth_n=1)
                a0 = max(1, int(len(pts) * 0.82))
                _tube(name + "_aglet%d" % (sg_ + 1), pts[a0:], N[a0:], lw * 0.55, lw * 0.55, [m_agl], nseg=10, parent=pose)
            # the knot
            tK = last.theta_of([sK - 0.004, sK + 0.004], [0.0, 0.0], gr)
            PK = last.eval(np.array([sK - 0.006, sK + 0.006]), tK); NK = last.normal(np.array([sK - 0.006, sK + 0.006]), tK)
            PK = PK + NK * (hK + lt * 2.0)
            _tube(name + "_knot", PK, NK, lw * 1.25, lt * 3.2, [m_lc], nseg=12, parent=pose)
        # ---- stitches
        paths_b = []
        def rows(G, levels, surf, zmin=0.006):
            for lev in levels:
                for rs_, rt_, closed in _iso_runs(last, gr, G, lev):
                    P = last.eval(rs_, rt_); N = last.normal(rs_, rt_)
                    P = P + N * surf
                    ok = P[:, 2] > last.zb(rs_) + zmin
                    cur = []
                    for i_ in range(len(P)):
                        if ok[i_]: cur.append(i_)
                        elif cur:
                            if len(cur) > 3: paths_b.append((P[cur], N[cur]))
                            cur = []
                    if len(cur) > 3: paths_b.append((P[cur], N[cur]))
        rise_min = Lt * 0.045
        rows(G_toe, [0.0022, 0.0048], 0.0012 + 5e-5, rise_min)
        rows(G_hc, [0.0022], 0.0013 + 5e-5, rise_min)
        rows(G_es, [0.0020, 0.0045], 0.0017 + 5e-5, rise_min)
        Vt, Ft = _stitch_geo(paths_b, 0.0032 * sc, 0.00032)
        if Vt is not None: parts["stitch"] = _obj(name + "_stitch", Vt, Ft.tolist(), [m_thr], parent=pose)
        if stripe:
            paths_b = []
            rows(G_st, [0.0018], 0.0012 + 5e-5, rise_min)
            m_thr2 = m_plain("snk_thread_st", _lum(stripe, 0.9), rough=0.55, sheen=0.4)
            Vt, Ft = _stitch_geo(paths_b, 0.0032 * sc, 0.00032)
            if Vt is not None: parts["stitch2"] = _obj(name + "_stitch2", Vt, Ft.tolist(), [m_thr2], parent=pose)
        _settle(pose, tilt)
        root["kind"] = "sneaker"; root["size_cm"] = size_cm
        return root
    finally:
        _MIRROR[0] = False


def _pair(builder, name, size_cm, loc, yaw, gap, splay, kicked, kick_tilt, **kw):
    root = bpy.data.objects.new(name, None); bpy.context.scene.collection.objects.link(root)
    root.location = loc; root.rotation_euler = (0, 0, yaw); root.empty_display_size = 0.08
    a = builder(name + "_L", size_cm, (0.0, gap / 2, 0.0), splay, side="L", **kw)
    if kicked:
        L = size_cm / 100
        b = builder(name + "_R", size_cm, (0.32 * L, -gap * 1.35, 0.0), -0.75, side="R", tilt=kick_tilt, **kw)
    else:
        b = builder(name + "_R", size_cm, (0.0, -gap / 2, 0.0), -splay, side="R", **kw)
    for o in (a, b): o.parent = root
    return root


def sneaker_pair(name, size_cm, loc, yaw, gap=None, splay=0.06, kicked=False, **kw):
    """a pair side by side (left shoe on the +Y side of the pair's own frame), toes along yaw, slight natural splay.
    kicked=True: the right shoe lies on its outer side a little ahead and turned away."""
    k = float(np.clip((23.0 - size_cm) / 9.0, 0, 1))
    gap = gap or size_cm / 100 * (0.40 + 0.08 * k)
    return _pair(sneaker, name, size_cm, loc, yaw, gap, splay, kicked, (1.50, 0.06), **kw)



# ============================================================================ closed body straight from a last
def _last_solid(name, last, nS, nT, mats, fm_fn=None, parent=None, uv=True, sharp=None, attrs_fn=None, deform=None, uv_plan=False):
    """the whole last (top and bottom) as one closed surface. fm_fn(fields) -> per-face material index.
    deform(P (nS, nT, 3), grid) -> P moves the points (dents, uneven padding) after the fields are taken."""
    gr = last.grid(nS, nT, 0.0, 2 * PI)
    P = (deform(gr["P"].copy(), gr) if deform is not None else gr["P"]).reshape(-1, 3)
    ii, jj = np.meshgrid(np.arange(nS - 1), np.arange(nT - 1), indexing="ij")
    ii, jj = ii.ravel(), jj.ravel()
    vid = lambda i, j: i * nT + np.where(j == nT - 1, 0, j)       # close the t seam exactly
    F = np.stack([vid(ii, jj), vid(ii, jj + 1), vid(ii + 1, jj + 1), vid(ii + 1, jj)], 1).tolist()
    fm = None
    if fm_fn is not None:
        fc = {k: 0.25 * (gr[k][:-1, :-1] + gr[k][1:, :-1] + gr[k][1:, 1:] + gr[k][:-1, 1:]).ravel() for k in ("S", "T", "Z", "Zf")}
        fm = fm_fn(fc)
    uvs = (P[:, :2].copy() if uv_plan else np.stack([gr["X"].ravel(), gr["Q"].ravel()], 1)) if uv else None   # uv_plan: a flat cut piece
    at = attrs_fn(gr) if attrs_fn else None
    return _obj(name, P, F, mats, fm, uvs, at, parent=parent, sharp=sharp)


# ============================================================================ slipper (surippa)
def _wob(rng, n=5, k0=20.0, k1=90.0):
    """smooth pseudo-noise of (x, y) in metres, about -1..1: a few random plane waves (deterministic per rng)."""
    ks = rng.uniform(k0, k1, n); th = rng.uniform(0, 2 * PI, n); ph = rng.uniform(0, 2 * PI, n); am = rng.uniform(0.5, 1.0, n)
    am = am / am.sum() * 1.6
    def f(x, y):
        x = np.asarray(x, float); y = np.asarray(y, float); out = np.zeros(np.broadcast(x, y).shape)
        for k, a, p, m in zip(ks, th, ph, am): out += m * np.sin(k * (x * np.cos(a) + y * np.sin(a)) + p)
        return out
    return f


def _spring(pose, L, toe, heel):
    """worn soles curl: lift the toe (last 45 % of the length) and the heel tip of every part, before settling."""
    for o in pose.children:
        if o.type != "MESH": continue
        n = len(o.data.vertices); V = np.empty(n * 3, np.float32); o.data.vertices.foreach_get("co", V); V = V.reshape(-1, 3)
        x = V[:, 0] / L
        V[:, 2] += toe * _sm((x - 0.05) / 0.45) ** 2 + heel * _sm((-0.33 - x) / 0.17) ** 2
        o.data.vertices.foreach_set("co", V.ravel()); o.data.update()


def slipper(name, color=(0.05, 0.06, 0.12), size_cm=26.0, loc=(0.0, 0.0, 0.0), yaw=0.0, dust=0.0, material="velour",
            sole=(0.06, 0.06, 0.065), piping=None, tilt=(0.0, 0.0), side="R", seed=0.0, wear=0.0, crease=0.0,
            sag=None, fade=None, lint=None, spring=None, bed_material=None, rot=None):
    """the Japanese house slipper: padded footbed with a bound edge, a padded band over the front with a bound opening,
    a rubber outsole. size_cm = slipper length (24 women, 26-27 men, 16-18 child). material 'velour', 'vinyl' or
    'ph:<id>' (Poly Haven fabric, true scale); bed_material: the footbed's own fabric (default = material).
    Age, all built as geometry and read by the fabric shader:
      wear   0..1  heel, ball and toes pressed into the footbed padding, the heel rim trodden, pile crushed there
      crease 0..1  transverse folds in the band where the foot flexes it (3-5 real folds, valleys and rolls)
      sag    0..1  the band's throat collapsed (default = wear)
      fade / lint  rubbed edges and fold crowns lose colour / grey fibres and pills in folds and seams
      spring metres the sole curls up at the toe (default grows with wear)
    The left and right are built from different seeds (dents, folds, texture offsets differ). Returns the root Empty."""
    _MIRROR[0] = (side == "L")
    try:
        root, pose = _root(name, loc, yaw)
        L = size_cm / 100.0
        k = float(np.clip((24.0 - size_cm) / 8.0, 0, 1)); lp = _lp(k)
        sc = (L / 0.26) ** 0.5
        sd = seed + (2.37 if side == "L" else 0.0) + size_cm * 0.01
        rng = np.random.default_rng(int(abs(sd) * 1000) % (2 ** 31))
        jit = lambda a, b: float(rng.uniform(a, b))
        sag = wear * jit(0.85, 1.15) if sag is None else sag * jit(0.85, 1.15)
        crease = crease * jit(0.85, 1.1)
        fade = 0.15 + 0.6 * wear if fade is None else fade
        lint = 0.25 + 0.6 * wear if lint is None else lint
        spring = (0.0025 + 0.0045 * wear) * sc * jit(0.8, 1.2) if spring is None else spring
        irr = 0.35 + 0.65 * wear
        W = L * lp(0.395, 0.43)
        Wt = _tab([0, .15, .35, .55, .72, .86, 1], [.80, .86, .84, .92, 1.0, .98, .92])
        w_fb = lambda s: (W / 2) * Wt(s) * _cap(s, .17, .26)
        t_out = lp(0.0048, 0.0040) * sc
        rp = lp(0.0027, 0.0024) * sc
        zp = t_out + rp * 0.9
        cz = lambda s: np.zeros_like(np.asarray(s, float))
        Htop = lambda s: lp(0.0068, 0.0056) * sc * _circ(np.asarray(s) / 0.07) ** 0.7 * _circ((1 - np.asarray(s)) / 0.07) ** 0.7
        fb = Last(L, -L / 2, cz, w_fb, lambda s: np.full_like(np.asarray(s, float), zp), Htop,
                  lambda s: (zp - t_out + 0.0006) * _cap(s, .17, .26) ** 0.5,
                  lambda s: np.full_like(np.asarray(s, float), 4.0), lambda s: np.full_like(np.asarray(s, float), 1.7), mb=8.0)
        if rot is None: rot = PI / 2 if "corduroy" in material else 0.0          # wales along the length
        kw = dict(dust=dust, seed=sd, L=L, fade=fade, lint=lint, rot=rot)
        if material == "vinyl":
            m_top = m_vinyl("sl_vinyl", color, dust, seed); m_band = m_top
        else:
            fk = material if material.startswith("ph:") else "velour"
            bk = bed_material or fk
            m_top = m_fabric("sl_bed", color, bk, wear=wear, rot=PI / 2 if "corduroy" in bk else 0.0, **{k_: v for k_, v in kw.items() if k_ != "rot"})
            m_band = m_fabric("sl_band", color, fk, crease=crease, **kw)
        pc = piping or _lum(color, 0.75)
        m_pip = m_vinyl("sl_piping", pc, dust * 0.7, seed, rough=0.42) if material == "vinyl" else \
            m_fabric("sl_piping", pc, "velour", dust * 0.7, seed=sd, fade=fade * 0.8, lint=lint * 0.6, rub0=0.55)
        m_in = m_fabric("sl_inner", _lum(color, 0.55), "velour", 0.0, seed=sd)
        m_sole = m_rubber("sl_sole", sole, 0.2 + 0.5 * wear, 0.0, rib=False, line=None, tread=True, sss=0.0, rough=0.6)
        # footbed: heel, ball and toes pressed into the padding, the heel rim trodden down, the padding uneven
        wb = _wob(rng, 6, 25.0, 70.0)
        # the owner's footprint pressed into the padding: heel cup, the lateral edge of the midfoot, ball, toe pads
        x0f = -L / 2
        fp = [(0.165, -0.07, 0.034, 0.028, 1.00), (0.40, -0.20, 0.060, 0.020, 0.38), (0.69, 0.02, 0.038, 0.048, 0.70),
              (0.86, 0.17, 0.016, 0.017, 0.45), (0.875, 0.00, 0.011, 0.011, 0.30), (0.865, -0.13, 0.010, 0.010, 0.25),
              (0.84, -0.25, 0.010, 0.010, 0.20)]
        fp = [(x0f + a * L + jit(-0.003, 0.003), b * W + jit(-0.002, 0.002), c * sc, d_ * sc, e * jit(0.85, 1.1)) for a, b, c, d_, e in fp]
        def plateau(x, y, cx, cy, sx, sy):
            r = np.sqrt(((x - cx) / sx) ** 2 + ((y - cy) / sy) ** 2)
            return 1.0 - _sm((r - 0.78) / 0.32)                   # flat-bottomed, with a definite wall
        fbA = {}
        def bed_deform(Pg, gr):
            x, y = Pg[..., 0], Pg[..., 1]
            st = np.sin(gr["T"]); top = st > 0
            wt = np.where(top, np.clip(st, 0, 1) ** 0.6, 0.0)
            pr = np.zeros_like(x)
            for cx, cy, sx, sy, dep in fp: pr = np.maximum(pr, dep * plateau(x, y, cx, cy, sx, sy))
            pr = pr * (0.85 + 0.15 * wb(x * 2.0, y * 2.0))
            dn = 0.0064 * sc * wear * pr
            rim = 0.0018 * wear * np.exp(-(gr["S"] / 0.06) ** 2) * (1.0 + 0.4 * np.tanh(-y / 0.02))
            dz = -(dn + rim) + irr * 0.00055 * wb(x, y)
            Pg[..., 2] += dz * wt
            ps = np.zeros_like(x)                                  # the stain/matting spreads softer than the dent
            for cx, cy, sx, sy, dep in fp:
                r = np.sqrt(((x - cx) / sx) ** 2 + ((y - cy) / sy) ** 2); ps = np.maximum(ps, dep * (1.0 - _sm((r - 0.35) / 1.0)))
            fbA["dent"] = (np.clip(ps * (0.75 + 0.25 * wb(x * 3.1 + 0.2, y * 3.1)), 0, 1) * top * (wear > 0)).ravel()
            fbA["rub"] = (np.clip(0.8 * np.exp(-(gr["S"] / 0.07) ** 2) + 0.4 * pr * wear, 0, 1) * top).ravel()
            fbA["lnt"] = (np.exp(-st / 0.22) * top).ravel()
            return Pg
        _last_solid(name + "_bed", fb, 161, 81, [m_top, m_pip], parent=pose,
                    fm_fn=lambda f: (f["T"] > PI).astype(int), deform=bed_deform, attrs_fn=lambda gr: fbA, uv_plan=True)
        # binding round the footbed edge (closed ring)
        s_l, t_l, P0, nrm = _plan_loop(fb, 120)
        C = np.column_stack([P0[:, :2] + nrm * rp * 0.35, P0[:, 2]])
        wp = _wob(rng, 5, 60.0, 260.0)
        C[:, 2] += 0.00035 * irr * wp(C[:, 0], C[:, 1])                  # a hand-sewn binding: not a perfect tube
        rr = rp * (1.0 + 0.10 * irr * wp(C[:, 1] + 0.3, C[:, 0]))
        _tube(name + "_piping", C, np.tile([0, 0, 1.0], (len(C), 1)), rr, rr * 0.95, [m_pip], nseg=12, closed=True,
              parent=pose, cap=False)
        m_thr = m_plain("sl_thread_%s" % material, _lum(color, 1.25), rough=0.75, sheen=0.3, spec=0.3)
        # the binding's stitch row round the heel (the front half is under the band), wandering a little
        sel = np.nonzero(s_l < 0.50)[0]
        k0 = np.argmax(np.diff(sel) > 1) + 1 if np.any(np.diff(sel) > 1) else 0
        sel = np.concatenate([sel[k0:], sel[:k0]])
        up = _norm(np.column_stack([-nrm[sel] * 0.55, np.full(len(sel), 0.85)]))
        wob1 = _wob(rng, 4, 200.0, 500.0)
        Pb = np.column_stack([C[sel, :2] - nrm[sel] * rp * (0.45 + 0.08 * wob1(C[sel, 0], C[sel, 1])[:, None]), C[sel, 2] + rp * 0.80])
        Vt, Ft = _stitch_geo([(Pb, up)], 0.0036 * sc, 0.00042)
        if Vt is not None: _obj(name + "_bedstitch", Vt, Ft.tolist(), [m_thr], parent=pose)
        # outsole
        sp_s = np.clip(s_l, 0.12, 0.88)
        spine = np.column_stack([fb.x0 + sp_s * L, np.zeros_like(sp_s)])
        B = P0[:, :2]
        dd = rp * 1.15
        rings = [(np.full(len(B), -0.004), np.full(len(B), t_out)),
                 (np.full(len(B), dd - 0.0006), np.full(len(B), t_out)),
                 (np.full(len(B), dd), np.full(len(B), t_out - 0.0007)),
                 (np.full(len(B), dd), np.full(len(B), 0.0009)),
                 (np.full(len(B), dd - 0.0011), np.full(len(B), 0.0))]
        _loft_solid(name + "_sole", B, nrm, spine, rings, lambda x, y: np.full_like(x, t_out), lambda x, y: np.zeros_like(x),
                    [m_sole], [0, 0, 0, 0], J=6, ring_attrs=[{}, {}, {}, {}, {}], parent=pose)
        # the band over the front
        Hb_t = _tab([0, .35, .45, .55, .65, .75, .85, .93, 1], np.array([.08, .122, .130, .125, .112, .092, .068, .046, .026]) * lp(1.0, 1.08))
        band = Last(L, -L / 2, cz, lambda s: w_fb(s) - rp * 0.45, lambda s: np.full_like(np.asarray(s, float), zp + rp * 0.35),
                    lambda s: L * Hb_t(s) * _circ((1 - np.asarray(s, float)) / 0.10) ** 0.6, lambda s: np.full_like(np.asarray(s, float), 0.001),
                    lambda s: np.full_like(np.asarray(s, float), 3.2), lambda s: np.full_like(np.asarray(s, float), 3.0))
        gb = band.grid(301, 161, 0.0, PI)
        so = lambda z: lp(.44, .42) + 0.075 * np.clip(z / (0.16 * L), 0, 1) ** 1.5
        G_b = (gb["S"] - so(gb["Z"])) * L
        thick = lp(0.0068, 0.0058) * sc
        # folds: transverse rolls and valleys where the foot flexes the band, curved, of unequal length and depth
        nf = 3 + int(round(1 * min(1.0, crease)))
        folds, d = [], 0.008 * sc
        Af = crease * 0.0026 * sc
        for kf in range(nf):                          # across the instep, near the throat: the main flex folds
            folds.append(dict(d=d, q=jit(-0.012, 0.012), a=jit(-0.22, 0.22), l=jit(0.020, 0.040) * sc, bend=jit(0.2, 1.0) * 0.006,
                              A=Af * 0.80 ** kf * jit(0.5, 1.3), wv=jit(0.0012, 0.0019), wr=jit(0.0032, 0.0050)))
            folds[-1]["bend"] *= 1 if rng.random() < 0.7 else -1
            d += jit(0.009, 0.020) * sc
        for sgn in (-1, 1):                            # where the band meets the footbed the folds run out diagonally
            for kk in range(int(rng.integers(1, 3))):
                folds.append(dict(d=jit(0.010, 0.030) * sc, q=sgn * jit(0.032, 0.046) * sc, a=sgn * jit(0.45, 0.85),
                                  l=jit(0.010, 0.018) * sc, bend=0.0, A=Af * jit(0.45, 0.8), wv=jit(0.0010, 0.0015), wr=jit(0.0028, 0.0038)))
        wb2 = _wob(rng, 7, 22.0, 70.0)
        def band_fields(S_, Q, Z):
            dS = (S_ - so(Z)) * L
            zf = np.clip(Z / (0.012 * sc), 0, 1)
            # the throat collapsed: crown pressed down most at the opening (more on the outer side), the crown flattened
            sg = -sag * 0.0085 * sc * np.exp(-(Q / 0.045) ** 2) * np.exp(-(np.maximum(dS, 0) / 0.055) ** 2) * (1 + 0.35 * np.tanh(Q / 0.03))
            sg = sg - sag * 0.0025 * sc * np.exp(-(Q / 0.03) ** 2) * np.exp(-(((1 - S_) - 0.25) / 0.15) ** 2)
            ex = sg + irr * 0.0009 * wb2(S_ * L, Q) * zf               # the padding gone lumpy
            crv = np.zeros_like(S_); crr = np.zeros_like(S_); Am = max(Af, 1e-9)
            for f_ in folds:
                ca, sa = np.cos(f_["a"]), np.sin(f_["a"])
                along = (dS - f_["d"]) * sa + (Q - f_["q"]) * ca
                u = (dS - f_["d"]) * ca - (Q - f_["q"]) * sa - f_["bend"] * (along / max(f_["l"], 1e-6)) ** 2
                env = np.exp(-((along / f_["l"]) ** 4)) * zf
                v = np.exp(-(u / f_["wv"]) ** 2); r = np.exp(-((np.abs(u) - f_["wr"]) / (0.65 * f_["wr"])) ** 2)
                ex = ex + f_["A"] * env * (0.55 * r - v)
                crv = np.maximum(crv, v * env * f_["A"] / Am); crr = np.maximum(crr, r * env * f_["A"] / Am)
            rub = np.clip(0.75 * np.exp(-np.maximum(dS, 0) / 0.007) + 0.85 * np.exp(-((1 - S_) / 0.12)) * np.exp(-(Q / 0.045) ** 2)
                          + 0.35 * np.clip(-sg / 0.004, 0, 1), 0, 1)
            lnt = np.clip(np.exp(-Z / 0.004) + 0.4 * np.exp(-np.maximum(dS, 0) / 0.004), 0, 1)
            return ex, dict(crv=np.clip(crv, 0, 1), crr=np.clip(crr, 0, 1), rub=rub, lnt=lnt)
        _panel(name + "_band", band, gb, G_b, 0.0, thick, [m_band, m_in, m_band], round_r=0.004, edge_min=0.5,
               parent=pose, sharp=80, lift=lambda fl: band_fields(fl["S"], fl["Q"], fl["Z"])[0],
               attrs_fn=lambda fl: band_fields(fl["S"], fl["Q"], fl["Z"])[1])
        def lift_at(s_, t_):
            fl = _fields_at(gb, np.asarray(s_) * (gb["nS"] - 1), np.asarray(t_) / PI * (gb["nT"] - 1))
            return band_fields(fl["S"], fl["Q"], fl["Z"])[0]
        # top-stitch round the band, a few mm above the footbed seam
        s0 = so(0.004) + 0.02
        ss = np.linspace(s0, 0.995, 70)
        tt = 0.32
        Pm = band.eval(ss, np.full_like(ss, tt)); Nm = band.normal(ss, np.full_like(ss, tt))
        Pl = band.eval(ss[::-1], np.full_like(ss, PI - tt)); Nl = band.normal(ss[::-1], np.full_like(ss, PI - tt))
        ex_s = np.concatenate([lift_at(ss, np.full_like(ss, tt)), lift_at(ss[::-1], np.full_like(ss, PI - tt))])
        Ns = np.concatenate([Nm, Nl])
        Ps = np.concatenate([Pm, Pl]) + Ns * (thick * 0.97 + ex_s)[:, None]
        paths = [(Ps, Ns)]
        # piping on the band's opening, and the binding's stitch row just below it
        runs = _iso_runs(band, gb, G_b, 0.0)
        runs2 = _iso_runs(band, gb, G_b, 0.0062 * sc)
        if runs2:
            rs2, rt2, _c = max(runs2, key=lambda r: len(r[0]))
            o2 = np.argsort(rt2); rs2, rt2 = rs2[o2], rt2[o2]
            P2_ = band.eval(rs2, rt2); N2_ = band.normal(rs2, rt2)
            paths.append((P2_ + N2_ * (thick * 0.97 + lift_at(rs2, rt2))[:, None], N2_))
        Vt, Ft = _stitch_geo(paths, 0.0034 * sc, 0.00045)
        if Vt is not None: _obj(name + "_stitch", Vt, Ft.tolist(), [m_thr], parent=pose)
        if runs:
            rs_, rt_, _c = max(runs, key=lambda r: len(r[0]))
            Pp = band.eval(rs_, rt_); Np = band.normal(rs_, rt_)
            Pp = Pp + Np * (thick * 0.5 * 0.5 + lift_at(rs_, rt_))[:, None]
            o = np.argsort(rt_); Pp, Np = Pp[o], Np[o]
            Pp, _ = _resample(Pp, 0.0015)
            Np = _norm(np.stack([np.interp(np.linspace(0, 1, len(Pp)), np.linspace(0, 1, len(o)), Np[:, c]) for c in range(3)], 1))
            rb = lp(0.0030, 0.0026) * sc
            _tube(name + "_bandpipe", Pp, Np, rb, rb, [m_pip], nseg=12, parent=pose, smooth_n=3)
        _spring(pose, L, spring, spring * 0.35)
        _settle(pose, tilt)
        root["kind"] = "slipper"; root["size_cm"] = size_cm
        return root
    finally:
        _MIRROR[0] = False


def slipper_pair(name, color, loc, yaw=PI / 2, size_cm=26.0, dust=0.0, gap=None, splay=0.03, kicked=False, **kw):
    """two slippers side by side, toes along yaw. kicked=True: one lies on its side a little ahead, turned."""
    gap = gap or size_cm / 100 * 0.43
    return _pair(lambda nm, sz, lc, yw, side="R", tilt=(0.0, 0.0), **k2: slipper(nm, color, sz, lc, yw, dust=dust, side=side, tilt=tilt, **k2),
                 name, size_cm, loc, yaw, gap, splay, kicked, (1.45, 0.05), **kw)


# ============================================================================ dress shoe (derby) and pump
def _heel_block(name, last, zsb_fn, s_breast, heel_h, mats, parent, taper=0.0015, lift_h=0.005, margin=0.0,
                bottom_scale=1.0, bottom_back=0.0, concave=0.0, nP=80):
    """a heel under the seat: plan = the last's feather line behind s_breast (offset by margin) closed by a slightly
    concave breast; rings from the sole's underside down to the floor; the last lift_h is a rubber top lift."""
    s_l, t_l, P0, nrm = _plan_loop(last, 160)
    sel = s_l <= s_breast
    B = P0[sel, :2] + nrm[sel] * margin
    s_sel = s_l[sel]
    # order the selected arc: medial side runs s 0->sb, lateral sb->0; join with a breast line (lateral -> medial)
    idx = np.nonzero(sel)[0]
    k0 = np.argmax(np.diff(idx) > 1) + 1 if np.any(np.diff(idx) > 1) else len(idx)
    order = np.concatenate([idx[k0:], idx[:k0]])
    B = P0[order, :2] + nrm[order] * margin
    s_o = s_l[order]
    a, b = B[-1], B[0]
    nb = 9
    u = np.linspace(0, 1, nb + 2)[1:-1]
    mid = a[None] + (b - a)[None] * u[:, None]
    nb_dir = np.array([1.0, 0.0])
    mid = mid - nb_dir[None] * (concave * np.sin(PI * u))[:, None]
    B = np.concatenate([B, mid]); s_o = np.concatenate([s_o, np.full(nb, s_breast)])
    Tn = np.roll(B, -1, 0) - np.roll(B, 1, 0)
    area = 0.5 * np.sum(B[:, 0] * np.roll(B[:, 1], -1) - np.roll(B[:, 0], -1) * B[:, 1])
    nr = _norm(np.stack([Tn[:, 1], -Tn[:, 0]], 1) if area > 0 else np.stack([-Tn[:, 1], Tn[:, 0]], 1))
    ctr = B.mean(0)
    top = zsb_fn(s_o) + 0.0006
    def ring(f, z, d=0.0):
        scl = 1 - (1 - bottom_scale) * f
        P = ctr + (B - ctr) * scl - np.array([bottom_back * f, 0.0]) + nr * d
        return P, z
    rings = []
    fr = [0.0, 0.35, 0.7, 1.0]
    for f in fr:
        zz = top + (lift_h - top) * f
        rings.append(ring(f ** (1 + concave * 40), zz, -taper * f))
    rings.append(ring(1.0, np.full(len(B), lift_h - 0.0003), -taper - 0.0001))
    rings.append(ring(1.0, np.full(len(B), 0.0008), -taper))
    rings.append(ring(1.0, np.full(len(B), 0.0), -taper - 0.0008))
    # convert to (d, z) relative to B along nr: build directly
    R = [np.column_stack([p, np.broadcast_to(z, (len(B),))]) for p, z in rings]
    J = 5
    spine = np.tile(ctr, (len(B), 1))
    tops = []
    for j in range(J, 0, -1):
        f = 1 - j / J
        xy = spine + f * (R[0][:, :2] - spine)
        tops.append(np.column_stack([xy, np.full(len(xy), R[0][:, 2].mean())]))
    bots = []
    cb = R[-1][:, :2].mean(0)
    for j in range(1, J + 1):
        f = 1 - j / J
        xy = cb + f * (R[-1][:, :2] - cb)
        bots.append(np.column_stack([xy, np.zeros(len(B))]))
    allr = tops + R + bots
    V, F = _ring_loft(allr)
    nL = len(B)
    fm = [0] * (nL * J) + [0] * nL * 3 + [1] * nL * 3 + [1] * (nL * J)
    hv = np.concatenate([np.full(nL, 0.0)] * J + [np.full(nL, (r[:, 2].mean() / max(top.mean(), 1e-6))) for r in R] + [np.zeros(nL)] * J)
    V2, F2, inv, first, keep = _weld(V, F)
    F2 = _orient_outward(V2, F2)
    uvh = np.column_stack([V2[:, 0] + V2[:, 1], V2[:, 2]])
    return _obj(name, V2, F2, mats, np.asarray(fm)[keep], uvh, {"heel_v": hv[first]}, parent=parent, sharp=40, weld=False)


def _dress_last(size_cm, kind):
    foot = size_cm / 100.0
    if kind == "derby":
        Lt = foot + 0.024
        Wt = _tab([0, .15, .30, .45, .58, .70, .80, .88, .95, 1], [.098, .098, .090, .094, .124, .150, .150, .136, .112, .09])
        cap_ab = (.12, .30)
        H = _tab([0, .1, .2, .3, .4, .5, .6, .7, .8, .88, .94, .98, 1],
                 [.30, .32, .33, .32, .285, .235, .185, .145, .112, .093, .077, .060, .042])
        heel_h, spring, sole_t = 0.024, 0.014, 0.0095          # toe spring 3.2 cm read as an elf shoe (it looked melted)
        nn, mm = 2.7, 2.6
        c_t = [0, 0, .012, .032]
    else:  # pump
        Lt = foot + 0.014
        Wt = _tab([0, .15, .30, .45, .58, .70, .80, .88, .95, 1], [.090, .090, .082, .086, .114, .130, .118, .090, .058, .036])
        cap_ab = (.12, .18)
        H = _tab([0, .1, .2, .3, .4, .5, .6, .7, .8, .88, .94, .98, 1],
                 [.24, .25, .25, .24, .21, .17, .132, .104, .080, .066, .052, .038, .026])
        heel_h, spring, sole_t = 0.042, 0.010, 0.0050
        nn, mm = 2.8, 2.6
        c_t = [0, 0, .010, .030]
        n_toe = 2.1
    w = lambda s: Lt * Wt(s) * _cap(s, cap_ab[0], cap_ab[1])
    c = lambda s: Lt * np.interp(s, [0, .35, .7, 1], c_t)
    def zsb(s):
        s = np.asarray(s, float)
        return heel_h * (1 - _sm((s - 0.21) / (0.66 - 0.21))) + spring * _sm((s - 0.74) / 0.26) ** 1.5
    zb = lambda s: zsb(s) + sole_t
    last = Last(Lt, -Lt / 2, c, w, zb, lambda s: Lt * H(s), lambda s: np.full_like(np.asarray(s, float), 0.002),
                (lambda s: nn + (n_toe - nn) * _sm((np.asarray(s, float) - 0.70) / 0.28)) if kind != "derby" else
                (lambda s: np.full_like(np.asarray(s, float), nn)), lambda s: np.full_like(np.asarray(s, float), mm),
                toe=(0.07, 0.6))
    return last, dict(zsb=zsb, heel_h=heel_h, sole_t=sole_t)


def _thin_sole(name, last, zsb, mats, parent, welt=0.0, edge=0.0012, insole_h=0.0012):
    """sole (and welt) under a dress last; mats: 0 insole, 1 welt, 2 sole edge, 3 sole bottom."""
    s_l, t_l, P0, nrm = _plan_loop(last, 120)
    B = P0[:, :2]
    zb = last.zb(s_l); zs = zsb(s_l); H = last.H(s_l); w = last.w(s_l); n_ = last.n(s_l); m_ = last.m(s_l)
    def inw(h):
        fr = np.clip(h / np.maximum(H, 1e-6), 0, 0.97)
        st = fr ** (m_ / 2); ct = np.sqrt(np.clip(1 - st ** 2, 0, 1))
        return w * (1 - ct ** (2 / n_))
    if welt:
        rings = [(-inw(insole_h) - 0.0015, zb + insole_h), (-inw(0.0025) - 0.0012, zb + 0.0025),
                 (-inw(0.0025) + 0.0010, zb + 0.0025), (np.full_like(zb, welt * 0.55), zb + 0.0006),
                 (np.full_like(zb, welt - 0.0004), zb + 0.0004), (np.full_like(zb, welt), zb - 0.0008),
                 (np.full_like(zb, welt), zb - 0.0028), (np.full_like(zb, welt + edge * 0.4), zb - 0.0031),
                 (np.full_like(zb, welt + edge * 0.4), zs + 0.0010), (np.full_like(zb, welt + edge * 0.1), zs)]
        rm = [0, 1, 1, 1, 1, 1, 2, 2, 2]
    else:
        rings = [(-inw(insole_h) - 0.0015, zb + insole_h), (-inw(0.002) - 0.0012, zb + 0.002),
                 (-inw(0.002) + 0.0006, zb + 0.002), (np.full_like(zb, edge), zb - 0.0005),
                 (np.full_like(zb, edge), zs + 0.0008), (np.full_like(zb, edge - 0.0006), zs)]
        rm = [0, 2, 2, 2, 2]
    sp_s = np.clip(s_l, 0.10, 0.90)
    spine = np.column_stack([last.x0 + sp_s * last.Lt, last.c(sp_s)])
    sc = lambda x: np.clip((np.asarray(x) - last.x0) / last.Lt, 0, 1)
    return _loft_solid(name, B, nrm, spine, rings, lambda x, y: last.zb(sc(x)) + insole_h, lambda x, y: zsb(sc(x)),
                       mats, rm, fill_mats=(0, 3), J=6, ring_attrs=[{}] * len(rings), parent=parent, sharp=40)


def _stitch_rows(last, gr, G, levels, surf, zmin, paths):
    for lev in levels:
        for rs_, rt_, closed in _iso_runs(last, gr, G, lev):
            P = last.eval(rs_, rt_); N = last.normal(rs_, rt_)
            P = P + N * surf
            ok = P[:, 2] > last.zb(rs_) + zmin
            cur = []
            for i_ in range(len(P)):
                if ok[i_]: cur.append(i_)
                elif cur:
                    if len(cur) > 3: paths.append((P[cur], N[cur]))
                    cur = []
            if len(cur) > 3: paths.append((P[cur], N[cur]))


def _collar_tube(name, last, gr, g_open, keep_fn, rn, re_, mats, parent, proud=0.0015, down=0.30, taper=0.01, closed_ok=True):
    nS, nT = gr["nS"], gr["nT"]
    runs = _iso_runs(last, gr, g_open, 0.0)
    best = None
    for rs_, rt_, closed in runs:
        fi = rs_ * (nS - 1); fj = (rt_ - gr["t0"]) / (gr["t1"] - gr["t0"]) * (nT - 1)
        ok = keep_fn(fi, fj)
        if ok.all():
            if best is None or len(rs_) > len(best[0]): best = (np.arange(len(rs_)), rs_, rt_, closed)
            continue
        k0 = int(np.argmin(ok)); idx = np.roll(np.arange(len(rs_)), -k0); okr = ok[idx]
        cur = []
        for i_, o_ in list(zip(idx, okr)) + [(None, False)]:
            if o_: cur.append(i_)
            elif cur:
                if best is None or len(cur) > len(best[0]): best = (np.array(cur), rs_, rt_, False)
                cur = []
    if best is None: return None
    sg, rs_, rt_, closed = best
    Pc0 = last.eval(rs_[sg], rt_[sg]); Nc0 = last.normal(rs_[sg], rt_[sg])
    if closed:
        Pc, Nc = Pc0[:-1], Nc0[:-1]
    else:
        Pc, _ = _resample(Pc0, 0.0012)
        Nc = _norm(np.stack([np.interp(np.linspace(0, 1, len(Pc)), np.linspace(0, 1, len(sg)), Nc0[:, c]) for c in range(3)], 1))
    for _ in range(4):
        if closed:
            Pc = 0.25 * np.roll(Pc, 1, 0) + 0.5 * Pc + 0.25 * np.roll(Pc, -1, 0)
        else:
            Pc[1:-1] = 0.25 * Pc[:-2] + 0.5 * Pc[1:-1] + 0.25 * Pc[2:]
    Tc = _norm((np.roll(Pc, -1, 0) - np.roll(Pc, 1, 0)) if closed else np.gradient(Pc, axis=0))
    E = _norm(np.cross(Nc, Tc))
    if E[:, 2].sum() < 0: E = -E
    Ls = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(Pc, axis=0), axis=1))])
    fct = np.ones(len(Pc)) if closed else 0.25 + 0.75 * _circ(np.minimum(Ls, Ls[-1] - Ls) / taper)
    C = Pc - Nc * (rn * fct - proud)[:, None] - E * (re_ * down * fct)[:, None]
    return _tube(name, C, Nc, re_ * fct, rn * fct, mats, nseg=16, parent=parent, closed=closed, cap=not closed)


def leather_shoe(name, size_cm=27.0, loc=(0.0, 0.0, 0.0), yaw=0.0, wear=0.0, color="black", tilt=(0.0, 0.0), side="R",
                 laces=True, mud=0.0, seed=0.0):
    """a man's plain-toe derby: polished calf, open lacing quarters over the vamp, a stitched storm welt, leather
    sole, stacked leather heel with a rubber top lift. color 'black' | 'brown' | (r, g, b). Returns the root Empty."""
    _MIRROR[0] = (side == "L")
    try:
        root, pose = _root(name, loc, yaw)
        last, sp = _dress_last(size_cm, "derby"); Lt = last.Lt
        sc = (Lt / 0.29) ** 0.5
        gr = last.grid(231, 171, 0.0, PI)
        S, Q, Z = gr["S"], gr["Q"], gr["Z"]; aQ = np.abs(Q)
        col = {"black": (0.016, 0.014, 0.013), "brown": (0.085, 0.036, 0.015)}.get(color, color) if isinstance(color, str) else color
        tl = _tab([0, .10, .20, .27, .32, .36, .40], [.215, .205, .18, .185, .22, .30, .42])
        g_col = Z - Lt * tl(S)
        qt = lambda s: Lt * np.interp(s, [.25, .35, .45, .56], [.030, .021, .014, .009])
        sfr = 0.58
        g_slot = r_and(qt(S) - aQ, (sfr - S) * Lt, 0.004)
        g_open = r_or(g_col, g_slot, 0.005)
        sq = lambda z: 0.47 + 0.13 * np.clip(z / (0.24 * Lt), 0, 1) ** 1.25
        G_q = r_and((sq(Z) - S) * Lt, -g_open, 0.0035)
        G_tg = r_and(r_and(qt(S) + Lt * 0.045 - aQ, (S - 0.275) * Lt, 0.010), (sfr + 0.035 - S) * Lt, 0.008)
        G_bs = r_and((0.030 - S) * Lt, -g_open, 0.001)
        lin_c = (0.30, 0.20, 0.12) if sum(col) < 0.3 else (0.42, 0.28, 0.16)
        m_up = m_leather("dby_leather_%s" % str(color), col, rough=0.30, coat=0.35, wear=wear, mud=mud, tile=0.12, nstr=0.45,
                         polish=(Lt * 0.18, Lt * 0.40), crease=True, edge_dark=0.0, seed=seed)
        m_lin = m_leather("dby_lining", lin_c, rough=0.55, tile=0.10, nstr=0.3)
        m_ins = m_leather("dby_insole", _lum(lin_c, 1.25), rough=0.6, tile=0.10, nstr=0.3)
        m_welt = m_leather("dby_welt_%s" % str(color), _lum(col, 1.1), rough=0.35, coat=0.3, tile=0.08, nstr=0.3)
        m_edge = m_plain("dby_edge", (0.012, 0.010, 0.009), rough=0.25, coat=0.6)
        m_bot = m_leather("dby_bottom", (0.24, 0.15, 0.08), rough=0.6, tile=0.2, nstr=0.25, wear=0.6)
        m_stack = m_plain("dby_stack", (0.03, 0.022, 0.016), rough=0.35, coat=0.4, noise=0.4)
        m_lift = m_rubber("dby_lift", (0.02, 0.02, 0.02), 0.2, 0.0, rib=False, tread=False, sss=0.0, rough=0.6)
        m_thr = m_plain("dby_thread", _lum(col, 1.6), rough=0.5, sheen=0.2)
        m_lc = m_plain("dby_lace", (0.015, 0.013, 0.012) if sum(col) < 0.3 else (0.06, 0.03, 0.015), rough=0.35, coat=0.3)
        m_hole = m_plain("dby_hole", (0.01, 0.01, 0.01), rough=0.9)
        _panel(name + "_vamp", last, gr, -g_open, -0.0018, 0.0018, [m_up, m_lin, m_up], round_r=0.001, edge_min=0.9, parent=pose)
        _panel(name + "_quarter", last, gr, G_q, 5e-5, 0.0013, [m_up, m_lin, m_up], round_r=0.0012, edge_min=0.5, parent=pose)
        _panel(name + "_backstay", last, gr, G_bs, 0.0013 + 1e-4, 0.0010, [m_up, m_lin, m_up], round_r=0.001, edge_min=0.5, parent=pose)
        _panel(name + "_tongue", last, gr, G_tg, -0.0032, 0.0022, [m_up, m_lin, m_up], round_r=0.003, edge_min=0.5, parent=pose,
               lift=lambda f: Lt * 0.35 * np.clip(0.36 - f["S"], 0, 1) ** 2)
        _collar_tube(name + "_collar", last, gr, g_open, lambda fi, fj: _bil(G_q, fi, fj) > -0.0005 + 0 * fi,
                     0.0016, 0.0019, [m_up], pose, proud=0.0012, down=0.2, taper=0.006)
        _thin_sole(name + "_sole", last, sp["zsb"], [m_ins, m_welt, m_edge, m_bot], pose, welt=0.0042 * sc)
        _heel_block(name + "_heel", last, sp["zsb"], 0.235, sp["heel_h"], [m_stack, m_lift], pose, taper=0.001,
                    lift_h=0.0055, margin=0.0042 * sc + 0.0004, concave=0.002)
        # eyelets (blind punched holes), straight-bar laces
        ne = 5
        se = np.linspace(0.40, sfr - 0.035, ne)
        cen, nor, E = [], [], {}
        for sg_ in (-1, 1):
            qe = sg_ * (qt(se) + Lt * 0.020)
            te = last.theta_of(se, qe, gr)
            Pe, Ne = last.eval(se, te), last.normal(se, te)
            E[sg_] = qe; cen.append(Pe + Ne * 0.00135); nor.append(Ne)
        cen, nor = np.concatenate(cen), np.concatenate(nor)
        _obj(name + "_holes", *_disc_geo(cen, nor, 0.0013, 0.001), mats=[m_hole], parent=pose, sharp=30)
        _obj(name + "_eyerim", *_ring_geo(cen, nor, 0.0015, 0.00035, rz=0.0002), mats=[m_up], parent=pose)
        paths = []
        _stitch_rows(last, gr, G_q, [0.0016, 0.0034], 0.0013 + 5e-5, 0.004, paths)
        _stitch_rows(last, gr, G_bs, [0.0015], 0.0023 + 1e-4, 0.004, paths)
        _stitch_rows(last, gr, -g_open, [0.0040], 0.0, 0.004, paths)
        # welt stitches: along the welt top
        s_l, t_l, P0, nrm = _plan_loop(last, 160)
        wp = np.column_stack([P0[:, :2] + nrm * 0.0042 * sc * 0.62, P0[:, 2] + 0.0006])
        wp = np.concatenate([wp, wp[:1]])
        paths.append((wp, np.tile([0, 0, 1.0], (len(wp), 1))))
        Vt, Ft = _stitch_geo(paths, 0.0026, 0.00028)
        _obj(name + "_stitch", Vt, Ft.tolist(), [m_thr], parent=pose)
        if laces:
            lr = 0.0009
            h0 = 0.0013 + lr + 0.0002
            for i in range(ne):
                pts, nn = _lace_path(last, gr, se[i], E[-1][i], se[i], E[1][i], h0, h0, 24, dip=3, dip_len=0.12)
                _tube(name + "_bar%d" % i, pts, nn, lr, lr, [m_lc], nseg=8, parent=pose)
            sK = se[0] - 0.012
            for sg_, ds, lean in ((-1, 0.06, 1.0), (1, 0.085, -0.3)):
                pts, nn = _lace_path(last, gr, se[0], E[sg_][0], sK, 0.0, h0, h0 + 0.002, 16, dip=1)
                _tube(name + "_up%d" % (sg_ + 1), pts, nn, lr, lr, [m_lc], nseg=8, parent=pose)
                ph = np.linspace(0, 2 * PI, 60)
                qq = sg_ * Lt * 0.10 * (1 - np.cos(ph)) / 2
                ss = sK + 0.024 * np.sin(ph) + lean * 0.035 * (1 - np.cos(ph)) / 2
                t_ = last.theta_of(ss, qq, gr); P = last.eval(ss, t_); N = last.normal(ss, t_)
                _tube(name + "_loop%d" % (sg_ + 1), P + N * (h0 + 0.0035 + 0.001 * np.sin(ph / 2) ** 2)[:, None], N, lr, lr,
                      [m_lc], nseg=8, parent=pose, smooth_n=2)
                u = np.linspace(0, 1, 30)
                qq = sg_ * Lt * (0.02 + 0.15 * u); ss = sK + ds * u ** 1.2
                t_ = last.theta_of(ss, qq, gr); P = last.eval(ss, t_); N = last.normal(ss, t_)
                _tube(name + "_tail%d" % (sg_ + 1), P + N * (h0 + 0.003 - 0.0015 * u)[:, None], N, lr, lr, [m_lc], nseg=8,
                      parent=pose, smooth_n=1)
            tK = last.theta_of([sK - 0.004, sK + 0.004], [0.0, 0.0], gr)
            PK = last.eval(np.array([sK - 0.005, sK + 0.005]), tK); NK = last.normal(np.array([sK - 0.005, sK + 0.005]), tK)
            _tube(name + "_knot", PK + NK * (h0 + 0.003), NK, lr * 2.4, lr * 2.0, [m_lc], nseg=10, parent=pose)
        _settle(pose, tilt)
        root["kind"] = "derby"; root["size_cm"] = size_cm
        return root
    finally:
        _MIRROR[0] = False


def pumps(name, size_cm=23.5, loc=(0.0, 0.0, 0.0), yaw=0.0, color=(0.014, 0.013, 0.013), tilt=(0.0, 0.0), side="R",
          wear=0.0, seed=0.0):
    """a woman's low pump: almond toe, low-cut vamp with a bound topline, a 4 cm covered block heel, thin leather
    sole, beige leather lining. Returns the root Empty."""
    _MIRROR[0] = (side == "L")
    try:
        root, pose = _root(name, loc, yaw)
        last, sp = _dress_last(size_cm, "pump"); Lt = last.Lt
        gr = last.grid(231, 171, 0.0, PI)
        S, Z = gr["S"], gr["Z"]
        tl = _tab([0, .10, .20, .30, .45, .58, .64, .68, .72], [.200, .180, .120, .085, .072, .076, .100, .20, .40])
        g_open = Z - Lt * tl(S)
        m_up = m_leather("pmp_leather", color, rough=0.34, coat=0.22, wear=wear, tile=0.06, nstr=0.9,
                         polish=(Lt * 0.25, Lt * 0.45), seed=seed)
        lin = (0.55, 0.42, 0.30)
        m_lin = m_leather("pmp_lining", lin, rough=0.5, tile=0.10, nstr=0.3)
        m_ins = m_leather("pmp_insole", _lum(lin, 1.1), rough=0.5, tile=0.10, nstr=0.3)
        m_edge = m_plain("pmp_edge", (0.012, 0.011, 0.011), rough=0.3, coat=0.5)
        m_bot = m_leather("pmp_bottom", (0.10, 0.08, 0.06), rough=0.6, tile=0.2, nstr=0.25, wear=0.4)
        m_lift = m_rubber("pmp_lift", (0.02, 0.02, 0.02), 0.2, 0.0, rib=False, tread=False, sss=0.0, rough=0.6)
        _panel(name + "_upper", last, gr, -g_open, -0.0016, 0.0016, [m_up, m_lin, m_up], round_r=0.001, edge_min=0.9, parent=pose)
        _collar_tube(name + "_binding", last, gr, g_open, lambda fi, fj: np.ones_like(fi, bool), 0.0011, 0.0013, [m_up], pose,
                     proud=0.0004, down=0.15)
        _thin_sole(name + "_sole", last, sp["zsb"], [m_ins, m_edge, m_edge, m_bot], pose, welt=0.0, edge=0.0008)
        _heel_block(name + "_heel", last, sp["zsb"], 0.215, sp["heel_h"], [m_up, m_lift], pose, taper=0.0, lift_h=0.004,
                    margin=0.0004, bottom_scale=0.55, bottom_back=0.006, concave=0.004)
        _settle(pose, tilt)
        root["kind"] = "pumps"; root["size_cm"] = size_cm
        return root
    finally:
        _MIRROR[0] = False


def leather_pair(name, size_cm, loc, yaw, gap=None, splay=0.05, kicked=False, **kw):
    gap = gap or size_cm / 100 * 0.40
    return _pair(leather_shoe, name, size_cm, loc, yaw, gap, splay, kicked, (1.45, 0.05), **kw)


def pumps_pair(name, size_cm, loc, yaw, gap=None, splay=0.04, kicked=False, **kw):
    gap = gap or size_cm / 100 * 0.37
    return _pair(pumps, name, size_cm, loc, yaw, gap, splay, kicked, (1.45, 0.05), **kw)
