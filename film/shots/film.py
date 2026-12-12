"""film.py: every shot of "7:10" that is not a look-dev script of its own (s07_door, s19_beam, s27_base).

  farm-render film.py --frames 1-120 --out DIR --include ../lib --include ../tex --include ../sim --extra="--shot 01"
  blender -b --factory-startup --python film.py -- --no-render --shot 15a --bake      (bake the rigid bodies once)

Shot numbers follow the shot list (cut.json). Each shot: the set and light of its era, the family's shoes in the
state of the story, the daruma in the state of its life, computed motion, a breathing camera.
"""
import sys, math, pathlib
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "lib"))
import numpy as np
import k3d, bpy
from mathutils import Vector, Quaternion, Euler, Matrix
import world as Wd
import props as Pr
import daruma_geo as DG
import shot as S

def extra(p):
    p.add_argument("--shot", required=True)
    p.add_argument("--bake", action="store_true")
    p.add_argument("--exposure", type=float, default=0.0)
    p.add_argument("--probe", action="store_true")
    p.add_argument("--figdbg", action="store_true")      # look-dev: show the invisible figures to the camera
    p.add_argument("--dadfab", type=str, default="")
    p.add_argument("--noon", type=float, default=0.0)    # look-dev: multiplies the noon sun and sky (0 = the NOON table)
    p.add_argument("--qk", type=float, default=2.4)      # shot 17: quake kick (rad/s) on the doll
    p.add_argument("--qp", type=float, default=0.45)     # shot 17: seconds between kicks (alternating)
    p.add_argument("--arc", type=str, default="")         # deg[,crane_m]: steady orbit of the camera round its target ("0" = none)
    p.add_argument("--cam", type=str, default="")         # look-dev: px,py,pz,tx,ty,tz,lens[,fstop] replaces the shot's camera
    p.add_argument("--fcam", type=str, default="")        # look-dev: follow-camera px,py,pz,lens for the fall shots
    p.add_argument("--mkey", type=str, default="")        # look-dev: moon key through the door glass: energy[,x,y,z,tx,ty,tz]
    p.add_argument("--dadbed", type=str, default="")
    p.add_argument("--navy", type=str, default="")
    p.add_argument("--ccam", type=str, default="0.86,1.38,0.25")      # shot 14c camera, x,y,height above the step
    p.add_argument("--ctg", type=str, default="0.64,1.64,0.015")      # shot 14c target
    p.add_argument("--hand", type=float, default=0.0)   # shots 1 and 28: the lamp that throws the hand's shadow (W; 0 = none)
    p.add_argument("--lean30", type=float, default=18.0)  # shot 30: the old daruma leans toward the new one (deg)
    p.add_argument("--arma", type=str, default="-0.25,-0.45")   # shot 12p: the mother's shoulder,elbow raise (rad) with her hand on his head
    p.add_argument("--ink", type=float, default=0.0)     # look-dev: Freestyle ink line width in px at 100% (0 = off)
    p.add_argument("--inkc", type=str, default="0.05,0.035,0.03")
    p.add_argument("--grade", type=str, default="")      # look-dev: temp,tint,sat,lift replaces the era grade ("0" = none)
    p.add_argument("--klamp", type=float, default=340.0)
    p.add_argument("--r26", type=lambda s: [float(v) for v in s.split(",")], default=[10.0, 18.0, 28.0, 0.0])
    p.add_argument("--ghost", type=int, default=1)   # kage shots: the room lamp behind the paper (W)
    p.add_argument("--kturn", type=float, default=-70.0)   # kage shots: the daruma turns this far (deg) to watch the paper
    p.add_argument("--kyaw", type=float, default=0.0)
    p.add_argument("--kcam", type=str, default="0.45,0.22,1.14,-0.05,3.18,1.05,28,5.6,2.9")
    p.add_argument("--kc", type=str, default="")          # kage shots: camera override
a = k3d.args(extra)
Wd.FIG_DEBUG[0] = a.figdbg
if a.dadfab: S.DAD_FABRIC = a.dadfab
if a.dadbed: S.DAD_BED = None if a.dadbed == "same" else a.dadbed
if a.navy: S.NAVY = tuple(float(v) for v in a.navy.split(","))
SH = {}
def shot(name, N):
    def deco(fn): SH[name] = (N, fn); return fn
    return deco

H = S.HOME
EYE1 = Vector((H[0] + 0.016, H[1] - DG.R * 0.93, H[2] + DG.EZ))
EYE2 = Vector((H[0] - 0.016, H[1] - DG.R * 0.93, H[2] + DG.EZ))
FACE = Vector((H[0], H[1] - DG.R * 0.95, H[2] + DG.FZ))


def paint_eye(N, which, age, era, t_touch, t_lift):
    """shots 1 and 28: a brush enters from the frame edge alone and paints one eye."""
    P, L = S.setup(a, N, era, sky=0.08)
    S.slippers(dad="step" if age == "new" else "kept", dust=0.0 if age == "new" else 0.3)
    if age == "new": dar = S.daruma("new", eye1=0.0)
    else: dar = S.daruma("old", eye2=0.0)
    S.at_rest(dar)
    e = EYE1 if which == 1 else EYE2
    S.keyval(dar, "eye%d" % which, [(1, 0.0), (t_touch + 4, 0.0), (t_touch + 30, 0.80), (t_lift, 1.0)])
    b = S.brush()
    side = 1 if which == 1 else -1
    d_in = Vector((0.55 * side, -0.35, 0.75))
    S.tool_path(b, [(1, e + d_in * 0.30, d_in), (t_touch - 6, e + d_in * 0.012, d_in), (t_touch, e + Vector((0, 0.002, 0)), d_in),
                    (t_touch + 14, e + Vector((0.002 * side, 0.002, -0.002)), d_in + Vector((0, 0, -0.1))),
                    (t_touch + 26, e + Vector((-0.002 * side, 0.002, 0.002)), d_in), (t_lift, e + d_in * 0.015, d_in),
                    (N, e + d_in * 0.30, d_in)])
    if a.hand > 0: S.hand_shadow(b, e, side, t_touch, energy=a.hand)     # a person's hand, as a shadow on the doll
    tg = e + Vector((0, 0, 0.002))
    fe = bpy.data.objects.new("eye_focus", None); fe.location = tg; bpy.context.scene.collection.objects.link(fe)   # focus on the eye being painted
    S.camera(N, tg + Vector((0.02 * side, -0.17, 0.012)), tg, p1=tg + Vector((0.016 * side, -0.15, 0.010)), lens=90, fstop=8.0,
             focus=fe, amp=0.0008)
    return P, L


@shot("01", 120)
def s01(N):
    """Morning. Macro: a brush tip loaded with sumi enters and touches the white eye; ink spreads; dolly in."""
    paint_eye(N, 1, "new", "morning", 40, 92)


@shot("02", 96)
def s02(N):
    """Pull back: the one black eye, wet, catching the light; the other eye white."""
    P, L = S.setup(a, N, "morning", sky=0.08)
    S.slippers(dad="step")
    dar = S.daruma("new"); S.at_rest(dar)
    S.camera(N, FACE + Vector((0.03, -0.20, 0.02)), FACE, p1=FACE + Vector((-0.06, -0.48, 0.10)), tg1=FACE + Vector((0, 0, -0.01)),
             lens=60, fstop=2.8, focus=S.face(dar), amp=0.0012)


@shot("03", 144)
def s03(N):
    """The daruma tipped back against the step; a red crayon (alone, from the frame edge) draws on its base: a stick
    dad with a briefcase walking toward a house."""
    P, L = S.setup(a, N, "morning", sky=0.08)
    S.slippers(dad="step")
    dar = S.daruma("new")
    Wd.lying(dar, (-0.10, 1.04), (math.radians(-112), 0.0, 0.0))
    bpy.context.view_layer.update()
    Mw = dar.matrix_world
    bc = Mw @ Vector((0, 0, 0.004)); n = (Mw.to_3x3() @ Vector((0, 0, -1))).normalized()
    # the crayon draws the picture left to right: its tip follows the drawing's own lines (tex/base_drawing_path.json,
    # one ink point per frame) and the material reveals each column as the tip passes it (the "drawx" wipe)
    import json as _json
    dp = _json.loads((Wd.TEX / "base_drawing_path.json").read_text())
    f0, K = 24, len(dp["path"])
    for k in range(K + 1):
        u = dp["umin"] + (dp["umax"] - dp["umin"]) * min(k, K - 1) / (K - 1)
        S.keyval(dar, "drawx", [(f0 + k, u + 0.004)])
    S.keyval(dar, "drawx", [(1, dp["umin"] - 0.01), (f0 - 1, dp["umin"] - 0.01), (f0 + K + 1, 2.0)])
    c = S.crayon()
    up = Vector((0, 0, 1)); side = n.cross(up).normalized()
    dirv = n * 0.6 + side * 0.5 + up * 0.3
    pts = [(f0 + k, Mw @ Vector((x, y, 0.0045)), dirv) for k, (x, y) in enumerate(dp["path"])]
    lift = lambda p: p + dirv.normalized() * 0.004
    S.tool_path(c, [(1, pts[0][1] + dirv * 0.25, dirv), (f0 - 6, lift(pts[0][1]), dirv)] + pts +
                [(f0 + K + 4, lift(pts[-1][1]), dirv), (N, pts[-1][1] + dirv * 0.25, dirv)], easing="linear")
    S.camera(N, bc + n * 0.24 + Vector((0, 0, 0.03)) - side * 0.04, bc, p1=bc + n * 0.20 + Vector((0, 0, 0.025)) - side * 0.03,
             lens=60, fstop=3.5, focus=float((n * 0.24).length), amp=0.001)


@shot("04", 120)
def s04(N):
    """Set down on the getabako: it rocks (computed) and settles, facing the door. Camera at its eye height."""
    P, L = S.setup(a, N, "morning", sky=0.08)
    S.slippers(dad="step")
    dar = S.daruma("new")
    S.rock(dar, N, th0=0.42, phi0=0.3)
    S.camera(N, (0.36, 0.60, 1.03), (0.66, 0.80, 1.00), p1=(0.40, 0.58, 1.02), lens=50, fstop=2.8, focus=S.face(dar))


@shot("05", 144)
def s05(N):
    """Its view at dusk: the frosted door, then the step with three pairs of slippers. Slow slide."""
    P, L = S.setup(a, N, "evening", sky=0.05)
    L["porch"].data.energy = 0.0
    S.slippers(dad="step")
    dar = S.daruma("new"); S.at_rest(dar)
    S.camera(N, (-0.62, 0.18, 1.30), (0.30, 1.15, 0.55), p1=(-0.55, 0.32, 1.28), tg1=(0.25, 1.20, 0.50), lens=24, fstop=5.6, focus=1.3)


@shot("06", 120)
def s06(N):
    """The wall clock: the minute hand reaches 7:10."""
    P, L = S.setup(a, N, "evening", sky=0.05)
    L["porch"].data.energy = 0.0
    S.clock(P, N, 7, 9, 57)
    c = Vector((-0.895, 0.75, 1.85))
    S.camera(N, c + Vector((0.42, -0.16, -0.08)), c, p1=c + Vector((0.36, -0.12, -0.06)), lens=50, fstop=2.8, focus=0.45)


def toe_to_toe(N, big="dad", kid_size=14.0, run=True, era="evening", door=1.0, extra_fn=None, hop=0):
    """shots 8, 10, 25: the big shoes stand on the tile; the little red-striped sneakers stop toe to toe with them."""
    P, L = S.setup(a, N, era, door_open=door, sky=0.05)
    S.slippers(dad="step" if big == "dad" else "kept", dust=0.0 if big == "dad" else 0.3)
    bx, by = 0.22, 0.40
    if big == "dad": S.dad_shoes(loc=(bx, by), yaw=math.pi / 2, wear=0.2)
    else: S.kid_shoes(27.5, loc=(bx, by), yaw=math.pi / 2, wear=0.5, mud=0.2, name="son")
    stop = (bx, by + 0.13 + kid_size / 200 + 0.040)            # a finger's gap between the toes: they meet, never touch
    if run:
        kL = Pr.sneaker("kid_L", kid_size, (0.5, 1.05, 0.0), -math.pi / 2, side="L", wear=0.2)
        kR = Pr.sneaker("kid_R", kid_size, (0.5, 1.05, 0.0), -math.pi / 2, side="R", wear=0.2)
        path = [(0.62, 1.30), (0.42, 0.98), (stop[0], stop[1])]
        S.walk_pair(kL, kR, path, 8, 40, stride=0.11, lift=0.03)
        for f in range(41, N + 1):
            for o in (kL, kR): o.keyframe_insert("location", frame=f); o.keyframe_insert("rotation_euler", frame=f)
        kid, limbs = Wd.mannequin("kid", 1.0)
        plen = sum(math.dist(p, q) for p, q in zip(path, path[1:]))
        Wd.walk_keys(kid, limbs, path, 8, speed=plen / (32 / 24), step=0.35)
    else:
        S.kid_shoes(kid_size, loc=stop, yaw=-math.pi / 2, wear=0.3)
    man, limbs = Wd.mannequin("father", 1.78)
    man.location = (bx, by - 0.02, 0.0); man.rotation_euler = (0, 0, math.pi / 2)
    dar = S.daruma("new" if big == "dad" else "old", eye2=0.0); S.at_rest(dar, yaw=-0.3)
    if extra_fn: extra_fn(P, L)
    # further back and longer: both pairs whole in frame, no wide-angle swelling of the near toe
    S.camera(N, (-0.60, 0.50, 0.20), (bx, stop[1] - 0.12, 0.04), p1=(-0.56, 0.52, 0.195), lens=55, fstop=4.0, focus=0.82)
    return P, L


@shot("08", 96)
def s08(N):
    """7:10, the father home: the boy's 14 cm red-striped sneakers skid in on the tile and stop toe to toe with his black shoes."""
    toe_to_toe(N, "dad", 14.0)


@shot("09", 96)
def s09(N):
    """The navy slippers are gone from the step (he is home). The door slams in the wind: the daruma rocks hard, tok."""
    P, L = S.setup(a, N, "evening", door_open=0.35, sky=0.05)
    L["house"].data.energy = 40.0; L["house2"].data.energy = 10.0
    S.slippers(dad=None)
    S.dad_shoes(loc=(0.18, 0.55)); S.kid_shoes(14.0, loc=(-0.18, 0.62), kicked=True)
    S.door_keys(P, [(1, 0.35), (10, 0.35), (16, 0.0)])
    dar = S.daruma("new")
    S.rock(dar, N, kicks=[(16 / 24, 12.0)], phi0=math.pi / 2 + 0.3)
    S.camera(N, (-0.42, 2.05, 1.15), (0.45, 0.70, 0.85), p1=(-0.38, 1.98, 1.13), lens=28, fstop=5.6, focus=1.9,
             shake=lambda f: (0, 0, 0.002 * math.exp(-(f - 16) / 4.0) * math.sin(f * 2.3)) if f >= 16 else (0, 0, 0))


def ritual(N, size, mood):
    def env(P, L):
        if mood == "rain":
            L["porch"].data.color = (0.75, 0.80, 1.0); L["dusk"].data.energy = 120.0
            for n in bpy.data.materials["tataki"].node_tree.nodes:
                if n.type == "BSDF_PRINCIPLED": n.inputs["Coat Weight"].default_value = 0.6; n.inputs["Coat Roughness"].default_value = 0.08
        if mood == "summer":
            k3d.sun(direction=(0.4, 0.9, -0.18), strength=3.0, angle=1.0, color=(1.0, 0.62, 0.30))
        if mood == "autumn":
            lm = Wd.simple("leaf", (0.55, 0.20, 0.04), rough=0.6)
            for k, (x, y, r) in enumerate(((-0.10, 0.20, 0.4), (0.45, 0.10, 2.1))):
                bpy.ops.mesh.primitive_circle_add(vertices=12, radius=0.025, fill_type="NGON", location=(x, y, 0.001))
                o = bpy.context.active_object; o.scale = (1.0, 0.55, 1.0); o.rotation_euler = (0, 0, r); o.data.materials.append(lm)
    toe_to_toe(N, "dad", size, run=False, era="evening", door=1.0, extra_fn=env)


@shot("10a", 96)
def s10a(N):
    """The ritual, rain: 7:10, toe to toe again, the sneakers a size bigger (15 cm)."""
    ritual(N, 15.0, "rain")


@shot("10b", 96)
def s10b(N):
    """The ritual, summer: toe to toe, 16 cm."""
    ritual(N, 16.0, "summer")


@shot("10c", 96)
def s10c(N):
    """The ritual, autumn: toe to toe, 17 cm."""
    ritual(N, 17.0, "autumn")


@shot("11", 144)
def s11(N):
    """7:10. The door stays shut. The daruma leans toward it and waits."""
    P, L = S.setup(a, N, "evening", sky=0.05, vol=0.02)
    L["porch"].data.energy = 0.0; L["house"].data.energy = 14.0
    S.clock(P, N, 7, 10, 0)
    S.slippers(dad="step"); S.kid_shoes(17.0, loc=(-0.20, 0.70))
    dar = S.daruma("new")
    S.perform(dar, N, beats=[(1.0, 5.0, 16.0, 0.9), (2.5, 3.7, 7.0, 0.4)], turns=[(0.3, 0.9, 29.0)], yaw=-0.9)
    # at the chime it turns from the clock to the door, leans toward it, strains a little further, and sinks back
    # in profile (from the front the lean did not read): it turns to face the door off frame right, leans
    # out over the empty space toward it, strains, and sinks back; a slow push
    S.camera(N, (0.24, 0.74, 1.00), (0.64, 0.70, 0.99), p1=(0.28, 0.745, 1.00), lens=40, fstop=4.0, focus=S.face(dar))


@shot("12", 120)
def s12(N):
    """The clock past 7:30. The navy slippers wait on the step."""
    P, L = S.setup(a, N, "night", sky=0.04)
    S.clock(P, N, 7, 34, 0)
    S.slippers(dad="step"); S.kid_shoes(17.0, loc=(-0.20, 0.70))
    dar = S.daruma("new"); S.at_rest(dar, yaw=-0.4)
    # the father's slippers sharp on the step, toes to the shut door far off in the dark; the hall's last warm light behind
    k3d.light("hall_rake", (0.75, 2.05, S.STEP_Z + 0.55), (0.15, 1.33, S.STEP_Z), 16.0, kind="AREA", size=(0.35, 0.25), color=(1.0, 0.70, 0.42))
    S.haze(0.004)
    S.camera(N, (0.42, 1.95, S.STEP_Z + 0.22), (0.05, 0.70, S.STEP_Z + 0.05), p1=(0.40, 1.89, S.STEP_Z + 0.21), lens=30, fstop=2.8, focus=0.65)


@shot("12m", 168)
def s12m(N):
    """The night of the funeral. Prayer beads left on the getabako beside the daruma; the camera cranes down to the tile:
    mourning shoes (the mother's black pumps, the boy's small black shoes), purification salt scattered at the threshold
    and its torn paper packet; the father's navy slippers still on the step, waiting."""
    P, L = S.setup(a, N, "night", sky=0.04)
    S.slippers(dad="step")
    dar = S.daruma("new")
    if a.shot == "12n": S.perform(dar, N, beats=[(0.6, 99.0, 15.0, 1.4)], yaw=-0.2)     # beside the beads it bows, slowly, and stays bowed
    else: S.at_rest(dar, yaw=-0.2)
    Pr.pumps_pair("mother", 23.5, (-0.08, 0.52, 0.0), -math.pi / 2)
    Pr.sneaker_pair("boy_black", 19.0, (0.24, 0.56, 0.0), -math.pi / 2, stripe=None, base=(0.035, 0.035, 0.04), sole=(0.06, 0.06, 0.065), wear=0.05)   # a child's plain black sneakers: not the father's lace-ups
    g = np.random.default_rng(12)
    # juzu: a loop of dark wooden beads, one large bead and a purple silk tassel, lying where they were put down
    wood = Wd.simple("juzu_wood", (0.05, 0.025, 0.015), rough=0.3, coat=0.5)
    silk = Wd.simple("juzu_silk", (0.035, 0.006, 0.05), rough=0.85, sheen=0.0)    # deep purple, not lilac
    cx, cy, cz = 0.53, 0.70, Wd.CAB_TOP
    for k in range(27):
        t = 2 * math.pi * k / 27; r = 0.0046
        x = cx + 0.050 * math.cos(t) + 0.004 * math.sin(3 * t); y = cy + 0.034 * math.sin(t)
        bpy.ops.mesh.primitive_uv_sphere_add(segments=16, ring_count=10, radius=r, location=(x, y, cz + r))
        o = bpy.context.active_object; o.data.materials.append(wood); bpy.ops.object.shade_smooth()
    bpy.ops.mesh.primitive_uv_sphere_add(segments=20, ring_count=12, radius=0.0075, location=(cx - 0.050, cy - 0.004, cz + 0.0075))
    o = bpy.context.active_object; o.data.materials.append(wood); bpy.ops.object.shade_smooth()
    # the tassel: a knotted head and a fringe of silk threads fanning out on the wood
    hx, hy = cx - 0.060, cy - 0.008
    bpy.ops.mesh.primitive_uv_sphere_add(segments=16, ring_count=10, radius=0.0045, location=(hx, hy, cz + 0.0045))
    o = bpy.context.active_object; o.scale = (1.4, 1.0, 0.9); o.data.materials.append(silk); bpy.ops.object.shade_smooth()
    th = math.radians(205)
    for k in range(36):
        a_ = th + g.normal(0, 0.16); L_ = g.uniform(0.030, 0.040); r0 = Vector((hx, hy, cz + 0.002))
        mid = r0 + Vector((math.cos(a_), math.sin(a_), 0)) * L_ / 2
        bpy.ops.mesh.primitive_cylinder_add(vertices=6, radius=0.00045, depth=L_, location=(mid.x, mid.y, cz + 0.0006 + g.uniform(0, 0.0015)))
        o = bpy.context.active_object; o.rotation_euler = (0, math.radians(90), a_); o.data.materials.append(silk)
    # kiyome-jio: salt thrown over the shoulders at the door, grains on the dark tile, densest where it was thrown
    V, F = [], []
    for k in range(1600):
        if k < 1200: x, y = g.normal(0.05, 0.07), g.normal(0.24, 0.045)
        else: x, y = g.uniform(-0.30, 0.40), g.uniform(0.08, 0.42)
        s = g.uniform(0.0005, 0.0011); R = Matrix.Rotation(g.uniform(0, 6.28), 3, Vector(g.normal(size=3)).normalized())
        b = len(V)
        for c in ((-1, -1, -1), (1, -1, -1), (1, 1, -1), (-1, 1, -1), (-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1)):
            V.append(tuple(Vector((x, y, s * 0.9)) + R @ (Vector(c) * s)))
        F += [(b, b + 3, b + 2, b + 1), (b + 4, b + 5, b + 6, b + 7), (b, b + 1, b + 5, b + 4), (b + 1, b + 2, b + 6, b + 5),
              (b + 2, b + 3, b + 7, b + 6), (b + 3, b, b + 4, b + 7)]
    salt = Wd.simple("salt", (0.98, 0.98, 0.97), rough=0.35, coat=0.6)
    k3d.mesh_object("salt", np.array(V), F, smooth_angle=0.2, material=salt)
    pk = k3d.solid_box("salt_packet", (-0.022, -0.032, 0.0), (0.022, 0.032, 0.0015), material=Wd.simple("packet_paper", (0.90, 0.88, 0.84), rough=0.8), bevel=0.0006)
    pk.location = (0.16, 0.30, 0.0); pk.rotation_euler = (0.0, 0.0, 0.5)
    # the hall's last warm light rakes the tile from the house side
    k3d.light("hall_rake", (0.70, 1.90, S.STEP_Z + 0.60), (0.05, 0.40, 0.0), 22.0, kind="AREA", size=(0.40, 0.30), color=(1.0, 0.72, 0.45))
    # the living room beyond the paper door at the back of the hall: a lamp on the floor behind the mother and the boy,
    # kneeling in profile, throws their silhouettes onto the washi (kage-e). Only the paper shows them. She breathes; the
    # boy leans until his head rests against her back.
    Wd.back_room_glow(P)
    sk = 0.62                                 # the paper is a door, not a screen: the pair at 0.62 fits it with room
    mom, mc = Wd.figure_sil("mother", sk, loc=(-0.24, 3.32, S.STEP_Z + 0.16))   # on the tatami, raised above the hall floor
    boy, bc = Wd.figure_sil("boy", sk, loc=(-0.24 + 0.36 * sk, 3.32, S.STEP_Z + 0.16), flip=True)
    ua, fa = bpy.data.objects["mother_uarm"], bpy.data.objects["mother_farm"]; A1, A2 = (float(v) for v in a.arma.split(","))
    sm = lambda f, f0, f1: (lambda u: u * u * (3 - 2 * u))(min(1.0, max(0.0, (f - f0) / (f1 - f0))))
    for f in range(1, N + 1, 2):
        t = f / 24.0
        # she breathes; from frame 34 she bends toward him and her hand comes up to the back of his head, then strokes it
        mc.rotation_euler = (0.0, 0.02 * math.sin(t * 2 * math.pi / 4.0) + 0.06 * sm(f, 50, 100), 0.0)
        mc.keyframe_insert("rotation_euler", frame=f)
        st = 0.10 * math.sin((t - 96 / 24.0) * 2 * math.pi * 0.6) * sm(f, 96, 108)      # the hand strokes his hair
        u = sm(f, 46, 90); ua.rotation_euler = (0.0, A1 * u, 0.0); fa.rotation_euler = (0.0, A2 * u + st, 0.0)
        ua.keyframe_insert("rotation_euler", frame=f); fa.keyframe_insert("rotation_euler", frame=f)
        # he sits bowed, his shoulders shaking (sobs), until her hand is on him; then he leans in against her
        sob = 0.035 * abs(math.sin(t * 2 * math.pi * 1.6)) * (1.0 - sm(f, 60, 90))
        bc.rotation_euler = (0.0, 0.05 + sob + 0.10 * sm(f, 80, 120), 0.0); bc.keyframe_insert("rotation_euler", frame=f)
    k3d.light("room_lamp", (-0.15, 4.75, S.STEP_Z + 0.55), (-0.15, 3.0, S.STEP_Z + 0.55), 900.0, kind="POINT", radius=0.03,
              color=(1.0, 0.72, 0.45))
    S.haze(0.003)
    if a.shot == "12n":            # the beads beside the daruma on the getabako, both sharp
        S.camera(N, (0.22, 0.78, 1.05), (0.58, 0.74, 0.98), p1=(0.25, 0.775, 1.045), lens=34, fstop=8.0, focus=0.42)   # side on: the bow reads
    elif a.shot == "12p":          # from the tile, past the father's slippers on the step, to the lit paper door: the two of them
        S.camera(N, (0.10, 0.60, 0.36), (-0.15, 3.18, 0.52), p1=(0.09, 0.72, 0.36), tg1=(-0.15, 3.18, 0.51), lens=52, fstop=5.6,
                 focus=2.55)
    else:                          # on the tile: the mourning shoes, the salt, the slippers waiting on the step behind
        S.camera(N, (-0.36, 0.02, 0.30), (0.06, 0.48, 0.03), p1=(-0.27, 0.08, 0.26), tg1=(0.08, 0.50, 0.03), lens=40, fstop=5.6,
                 focus=0.62)


@shot("12n", 96)
def s12n(N):
    """The night of the funeral: prayer beads beside the daruma on the getabako. It bows, slowly, and stays bowed."""
    s12m(N)


@shot("12p", 168)
def s12p(N):
    """The same night: the mother and the boy kneel in the next room; the lamp behind them puts them on the paper door.
    He sobs, his shoulders shaking; she reaches out to him and he leans into her."""
    s12m(N)


@shot("13", 144)
def s13(N):
    """Another 7:10, the door shut, the porch dark: the small sneakers walk out to the tile, in the toe-to-toe framing of
    shots 8 and 10, and stop toe to toe with nothing. The place where the big shoes stood is empty."""
    P, L = S.setup(a, N, "evening", door_open=0.0, sky=0.05)
    L["porch"].data.energy = 0.0; L["house"].data.energy = 40.0
    S.slippers(dad="step")
    bx, by, ks = 0.22, 0.40, 18.0
    stop = (bx, by + 0.13 + ks / 200 + 0.012)
    S.kid_shoes(ks, loc=stop, yaw=-math.pi / 2, wear=0.3)          # the same place as shots 8 and 10; nothing to touch
    dar = S.daruma("new"); S.at_rest(dar, yaw=-0.2)
    S.camera(N, (-0.32, 0.55, 0.075), (bx, stop[1] - 0.10, 0.04), p1=(-0.28, 0.56, 0.07), lens=40, fstop=2.8, focus=0.56)


@shot("14", 144)
def s14(N):
    """Night. The navy slippers have been moved to the back of the step, side by side: kept."""
    P, L = S.setup(a, N, "night", sky=0.04)
    S.slippers(dad="kept")
    # moonlight through the frosted door rakes low across the step: pile, creases, the worn footbeds
    k3d.light("moon_slit", (0.40, 1.20, S.STEP_Z + 0.60), (0.62, 1.64, S.STEP_Z), 25.0, kind="SPOT", cone=30, blend=0.45, radius=0.03, color=(0.55, 0.66, 1.0))
    for nm in ("house", "moon"):
        if nm in L: L[nm].data.energy *= 0.35
    S.haze(0.004)
    S.camera(N, (0.30, 0.98, S.STEP_Z + 0.09), (0.60, 1.70, S.STEP_Z + 0.05), p1=(0.31, 1.02, S.STEP_Z + 0.09), lens=40, fstop=2.8, focus=0.72)



def HOPS(src):
    """the daruma hops with joy, a push toward the lift at each takai-takai of the lift (frames 114, 134, 158)."""
    return [((f - src) / 24 - 0.2, (f - src) / 24 + 0.1, 12.0, 0.12) for f in (114, 134, 158) if f - src > 6]


def kage_shot(N, scene, era="evening", lamp=None, color=(1.0, 0.70, 0.40), lamp_pos=(0.0, 4.75, 1.35), flicker=0.0,
              dar_age="new", eye2=0.0, turn=0.0, turn_t=(2.5, 3.5), beads=False, cam=None, kw=None, src=0, dbeats=()):
    """a scene of the family's shadow theatre on the paper door, the daruma on the getabako in front."""
    P, L = S.setup(a, N + src, era, sky=0.03)
    for nm in ("porch", "dusk", "house", "house2", "moon", "sky", "sun"):
        if nm in L: L[nm].data.energy *= 0.15
    if "ceiling" in L: L["ceiling"].data.energy *= 0.35
    st = Wd.kage_stage(lamp=lamp or a.klamp, color=color, lamp_pos=lamp_pos)
    if flicker > 0:          # a candle: the lamp breathes
        import random; rnd = random.Random(7); e0 = st["lamp"].data.energy
        for f in range(1, N + src + 1, 2):
            st["lamp"].data.energy = e0 * (1 + flicker * (0.6 * math.sin(f * 0.31) + 0.4 * (rnd.random() - 0.5)))
            st["lamp"].data.keyframe_insert("energy", frame=f)
    bpy.context.scene.render.use_motion_blur = False
    import kage as K, kage_scenes as KS
    A = getattr(KS, scene)(**(kw or {}))
    for i, (nm, ac) in enumerate(A.items()):
        rig = K.build(ac["parts"], nm, (ac["origin"][0], 3.32 + 0.02 * i, st["floor"] + ac["origin"][1]), face=ac["face"], scale=ac["scale"],
                      fade=[(f - src, v) for f, v in ac["fade"]] if ac.get("fade") else None)
        K.perform(rig, [(f - src, p, r, e) for f, p, r, e in ac["keys"]], 1, N, step=2, shut=[(a0 - src, b0 - src) for a0, b0 in ac.get("shut", ())])
    dar = S.daruma(dar_age, eye2=eye2) if dar_age == "old" else S.daruma("new")
    if turn or dbeats: S.perform(dar, N, beats=list(dbeats), turns=[(turn_t[0], turn_t[1], turn)] if turn else [], yaw=a.kyaw)
    else: S.at_rest(dar, yaw=a.kyaw)
    key = k3d.light("dar_key", (0.25, 0.35, 1.45), (0.66, 0.80, 1.02), 10.0, kind="AREA", size=(0.25, 0.25), color=(1.0, 0.62, 0.36))
    k3d.link_light(key, [dar])
    c = [float(v) for v in (cam or a.kcam).split(",")]
    S.camera(N, tuple(c[:3]), tuple(c[3:6]), p1=(c[0] - 0.02, c[1] + 0.06, c[2]), lens=c[6], fstop=c[7], focus=c[8])
    return A


@shot("00k", 144)
def s00k(N):
    """The first morning: on the paper door, the father kneels at the low table with the new daruma and paints its first
    eye; the boy kneels beside him, leans in, and throws up his arms."""
    kage_shot(N, "morning", era="morning", lamp=420.0, color=(1.0, 0.93, 0.82), lamp_pos=(0.6, 5.0, 1.9), cam=a.kc or "-0.15,0.80,0.80,-0.30,3.18,0.62,45,5.6,2.4")


@shot("10k1", 96)
def s10k1(N):
    """The ritual, a year on: 7:10, the boy (bigger) runs into his father's arms and is swung round by the arms, legs flying."""
    kage_shot(N, "lift", kw=dict(boy_h=1.16, boy_hat=False, style="swing"), src=56, turn=-70.0, turn_t=(0.0, 0.05), dbeats=HOPS(56))


@shot("10k2", 96)
def s10k2(N):
    """The ritual, the first school year: the boy with his randoseru is almost too big; his father, knees bent, gets him only chest-high, wobbles, sets him down and puts a hand on his head; the boy laughs."""
    import kage as K
    kage_shot(N, "lift", kw=dict(boy_h=1.28, kid_fn=lambda: K.child(1.28, hat=False, bag=True), style="strain"), src=56, turn=-70.0, turn_t=(0.0, 0.05), dbeats=HOPS(56))


@shot("11w", 72)
def s11w(N):
    """7:10. The door stays shut. On the paper the boy kneels facing the hall, waiting; the evening goes; his head drops
    and he falls asleep where he waited."""
    # the daruma waits with him: it turns to him (the whole wait, 216 frames, is cut as 11w wide / 11c close / 11s wide)
    kage_shot(N, "wait", lamp=240.0, cam=a.kc or "0.45,0.22,1.12,0.0,3.18,0.85,28,5.6,2.9", turn=-70.0, turn_t=(0.4, 1.6))


@shot("11c", 96)
def s11c(N):
    """the wait, close: the boy's head drops, he jerks awake, keeps waiting."""
    kage_shot(N, "wait", lamp=240.0, src=72, cam=a.kc or "0.10,1.60,0.70,-0.20,3.18,0.56,40,4.0,1.62")


@shot("11s", 60)
def s11s(N):
    """the wait, wide again: he is asleep where he waited; the daruma leans toward him and stays leaning."""
    kage_shot(N, "wait", lamp=240.0, src=156, cam=a.kc or "0.45,0.22,1.12,0.0,3.18,0.85,28,5.6,2.9", turn=-70.0, turn_t=(0.0, 0.05),
              dbeats=[(0.6, 2.6, 8.0, 0.5)])


@shot("12k", 168)
def s12k(N):
    """The night of the funeral: by candlelight, the mother and the boy kneel before the family altar; he sobs, his
    shoulders shaking; she reaches out to him and draws him in; he leans back into her."""
    kage_shot(N, "funeral", era="night", lamp=175.0, color=(1.0, 0.58, 0.26), lamp_pos=(-0.2, 4.5, 0.75), flicker=0.18, cam=a.kc or "-0.02,1.55,0.72,-0.16,3.18,0.56,40,4.0,1.66")


@shot("16g", 288)
def s16g(N):
    """The years: at 7:10 the boy kneels at the altar, hands together, and bows; each visit fades into the next, the boy
    a schoolboy, a high-school boy in his gakuran, a young man in a suit."""
    kage_shot(N, "growth", lamp=250.0, color=(1.0, 0.66, 0.34), lamp_pos=(-0.2, 4.6, 1.0), flicker=0.08, cam=a.kc or "-0.05,0.95,0.80,-0.10,3.18,0.62,40,5.6,2.25")


@shot("25k", 216)
def s25k(N):
    """Years later, 7:10: the son's shadow comes in, crouches, opens his arms; his small child runs in and he lifts the child
    high, as his father lifted him, then onto his shoulders, and carries the child off. In front, the old daruma turns to watch."""
    import kage as K
    kage_shot(N, "lift", kw=dict(kid_fn=lambda: K.toddler(0.88), boy_h=0.88, father_fn=K.son, style="shoulders"), dar_age="old", turn=-70.0, turn_t=(60 / 24, 84 / 24), dbeats=HOPS(0))


@shot("08k", 216)
def s08k(N):
    """7:10, the father home: on the paper door of the room his shadow comes in, crouches and opens his arms; the boy's
    shadow runs in and leaps; he lifts him high (takai-takai), twice, and carries him off in a hug. In front, the
    daruma on the getabako turns to watch them."""
    P, L = S.setup(a, N, "evening", sky=0.03)
    for nm in ("porch", "dusk", "house", "house2"):
        if nm in L: L[nm].data.energy *= 0.15
    if "ceiling" in L: L["ceiling"].data.energy *= 0.35
    st = Wd.kage_stage(lamp=a.klamp)
    bpy.context.scene.render.use_motion_blur = False
    import kage as K, kage_scenes as KS
    A = KS.lift(N)
    for nm, ac in A.items():
        rig = K.build(ac["parts"], nm, (ac["origin"][0], 3.32 + (0.02 if nm == "boy" else 0.0), st["floor"] + ac["origin"][1]), face=ac["face"], scale=ac["scale"])
        K.perform(rig, ac["keys"], 1, N, step=2, shut=ac.get("shut", ()))
    dar = S.daruma("new")
    S.perform(dar, N, beats=HOPS(0), turns=[(60 / 24, 84 / 24, a.kturn)], yaw=a.kyaw)
    key = k3d.light("dar_key", (0.25, 0.35, 1.45), (0.66, 0.80, 1.02), 10.0, kind="AREA", size=(0.25, 0.25), color=(1.0, 0.62, 0.36))
    k3d.link_light(key, [dar])
    c = [float(v) for v in a.kcam.split(",")]
    S.camera(N, tuple(c[:3]), tuple(c[3:6]), p1=(c[0] - 0.02, c[1] + 0.06, c[2]), lens=c[6], fstop=c[7], focus=c[8])


def follow_cam(N, simname, pos, lens=28, fstop=4.0, lag=0.18, lead=(0, 0, 0.02), drift=0.04, still_to=None, focus_obj=None):
    """an operator's camera on a fall: fixed spot, pans after the doll with a lag (it reads the baked sim), leans a few
    cm toward it. still_to: frame target to ease the final framing to (the doll at rest)."""
    import json
    jp = Wd.FILM / "sim" / (simname + ".json")
    tr = json.loads(jp.read_text())["daruma_rb"]
    pts = [Vector(r[1:4]) + Vector(lead) for r in tr]
    k = 1.0 - math.exp(-1.0 / max(0.5, lag * 24))       # two first-order lags in series: an operator catching up
    t1 = pts[0].copy(); tg = [pts[0].copy()]
    for f in range(1, N):
        p = pts[min(f, len(pts) - 1)]
        t1 = t1 + (p - t1) * k; tg.append(tg[-1] + (t1 - tg[-1]) * k)
    p0 = Vector(pos); keys = []
    for f in range(1, N + 1):
        t = tg[f - 1]; d = (t - p0); d.z = 0
        cp = p0 + (d.normalized() * drift if d.length > 1e-6 else Vector((0, 0, 0)))
        keys.append((f, tuple(cp), tuple(t)))
    return S.camera(N, keys[0][1], keys[0][2], keys=keys, easing="linear", lens=lens, fstop=fstop, focus=focus_obj)


@shot("14c", 48)
def s14c(N):
    """look-dev close-up of shot 14's kept slippers in shot 14's light: band folds, worn footbeds, stitching, contact."""
    s14(N)
    for o in [o for o in bpy.data.objects if o.type == "CAMERA"]: bpy.data.objects.remove(o)
    c = [float(v) for v in a.ccam.split(",")]
    g = [float(v) for v in a.ctg.split(",")]
    tg, cp = (g[0], g[1], S.STEP_Z + g[2]), (c[0], c[1], S.STEP_Z + c[2])
    S.camera(N, cp, tg, lens=50, fstop=4.0, focus=(Vector(tg) - Vector(cp)).length, amp=0.0005)


def fall_scene(N, name, era, kid_size, push, cam, age="years", bake=False, door=0.0, extra_fn=None, shake=None, slip_dust=0.3):
    """a fall: the daruma knocked off (Bullet, baked), it lands, rolls and rights itself."""
    P, L = S.setup(a, N, era, door_open=door, sky=0.05)
    bpy.context.scene.render.motion_blur_shutter = 0.2
    S.slippers(dad="kept", dust=slip_dust)
    S.kid_shoes(kid_size, loc=(-0.25, 0.66), kicked=True, mud=0.2)
    dar = S.daruma(age); S.at_rest(dar, yaw=0.15)
    sim = S.Sim(name, N); sim.set_colliders(door=door < 0.5, shake=shake)
    sim.daruma(dar)
    if push: push(sim)
    if extra_fn: extra_fn(P, L, sim)
    sim.run(a.bake)
    if cam[0] == "follow":
        if a.fcam:
            v = [float(x) for x in a.fcam.split(",")]; cam = ("follow", tuple(v[:3]), v[3])
        follow_cam(N, name, cam[1], lens=cam[2], focus_obj=S.face(dar), lag=cam[3] if len(cam) > 3 else 0.05)
    else:
        S.camera(N, *cam[:2], p1=cam[2], lens=cam[3], fstop=4.0, focus=cam[4])
    return P, L, dar


def bag_push(start, land, end, f_land, f_end, size=(0.30, 0.22, 0.11), back=None, color=(0.20, 0.025, 0.02)):
    """a bag thrown in an arc lands at land (frame f_land) and slides to end (f_end); back: (pos, frame) it rebounds to."""
    def push(sim):
        bag = S.schoolbag("bag", size=size, color=color)
        bag.location = start; bag.keyframe_insert("location", frame=1); sim.pusher(bag)
        for f in range(1, f_end + 1):
            if f <= f_land:
                u = (f - 1) / (f_land - 1); p = Vector(start).lerp(Vector(land), u); p.z += 0.35 * math.sin(math.pi * u) * (1 - u)
            else:
                u = float(k3d.ease((f - f_land) / (f_end - f_land), "out")); p = Vector(land).lerp(Vector(end), u)
            bag.location = p; bag.keyframe_insert("location", frame=f)
        if back:
            for f in range(f_end + 1, back[1] + 1):
                u = float(k3d.ease((f - f_end) / (back[1] - f_end), "inout")); bag.location = Vector(end).lerp(Vector(back[0]), u)
                bag.keyframe_insert("location", frame=f)
    return push


@shot("15a", 132)
def s15a(N):
    """Years: a school bag thrown onto the getabako shoves the daruma off; it bounces on the tile, rolls, rights itself."""
    top = Wd.CAB_TOP + 0.0
    fall_scene(N, "s15a", "noon", 19.0, bag_push((0.81, 1.9, 1.6), (0.81, 0.76, top), (0.60, 0.76, top), 24, 46, size=(0.18, 0.28, 0.16)),
               ("follow", (0.05, 0.18, 0.85), 30, 0.05))


@shot("15b", 132)
def s15b(N):
    """Noon: muddy 19 cm sneakers on the tile, the sun patch crossing it; the navy slippers greying at the back of the step."""
    P, L = S.setup(a, N, "noon", sky=0.05)
    S.slippers(dad="kept", dust=0.35)
    S.kid_shoes(19.0, loc=(-0.15, 0.55), kicked=True, mud=0.6)
    sun = L["sun"]; sun.rotation_mode = "QUATERNION"
    for f in (1, N):
        d = Vector((0.25 + 0.15 * (f - 1) / (N - 1), 0.9, -0.55)); sun.rotation_quaternion = Vector((0, 0, -1)).rotation_difference(d.normalized())
        sun.keyframe_insert("rotation_quaternion", frame=f)
    dar = S.daruma("years"); S.at_rest(dar, yaw=0.1)
    S.camera(N, (0.10, 0.10, 1.25), (-0.10, 0.85, 0.10), p1=(0.12, 0.16, 1.22), lens=30, fstop=5.6, focus=1.3)


@shot("15c", 132)
def s15c(N):
    """A football rolls in through the open door and thumps the getabako: the daruma rocks over and climbs back."""
    def ballin(P, L, sim):
        b = S.ball("ball")
        keys = [(1, (0.25, -1.2, 0.105)), (30, (0.40, 0.30, 0.105)), (34, (0.44, 0.40, 0.105)), (70, (0.10, 0.75, 0.105))]
        for f in range(1, N + 1):
            b.location = S._vinterp(keys, f, "linear") if f <= 70 else Vector(keys[-1][1])
            b.keyframe_insert("location", frame=f)
        b.rotation_mode = "XYZ"
        for f in (1, 30, 70): b.rotation_euler = (-f * 0.12, 0, 0); b.keyframe_insert("rotation_euler", frame=f)
    P, L = S.setup(a, N, "noon", door_open=1.0, sky=0.05)
    bpy.context.scene.render.motion_blur_shutter = 0.25
    S.slippers(dad="kept", dust=0.4)
    S.kid_shoes(21.0, loc=(-0.25, 0.66), kicked=True, mud=0.3)
    dar = S.daruma("years")
    S.rock(dar, N, kicks=[(33 / 24, 10.0)], phi0=0.2)
    ballin(P, L, None)
    # from the step, looking out: the ball comes in from the bright doorway, thumps the getabako, the daruma rocks above it
    S.camera(N, (-0.32, 1.66, 1.02), (0.36, 0.20, 0.62), p1=(-0.30, 1.62, 1.01), lens=22, fstop=5.6, focus=1.30)


@shot("15d", 96)
def s15d(N):
    """7:10 again, the door shut. Shorter now."""
    P, L = S.setup(a, N, "night", sky=0.04)
    S.clock(P, N, 7, 9, 58)
    c = Vector((-0.895, 0.75, 1.85))
    S.camera(N, c + Vector((0.55, -0.30, -0.25)), c, p1=c + Vector((0.50, -0.28, -0.23)), lens=40, fstop=4.0, focus=0.65)


@shot("15e", 132)
def s15e(N):
    """Rain. The getabako door is slammed shut (a boy in a hurry): the jolt throws the daruma far over; it climbs back."""
    P, L = S.setup(a, N, "evening", sky=0.05)
    S.slippers(dad="kept", dust=0.45)
    S.kid_shoes(22.0, loc=(-0.25, 0.66), kicked=True, mud=0.4)
    dar = S.daruma("years")
    S.rock(dar, N, kicks=[(30 / 24, -16.0)], phi0=0.1)
    S.camera(N, (0.18, 0.18, 1.12), FACE, p1=(0.22, 0.24, 1.10), lens=32, fstop=4.0, focus=S.face(dar))
    L["porch"].data.energy = 0.0; L["dusk"].data.energy = 110.0


@shot("15f", 132)
def s15f(N):
    """School shoes now (23 cm loafers), and the navy slippers grey with dust at the back of the step."""
    P, L = S.setup(a, N, "noon", sky=0.05)
    S.slippers(dad="kept", dust=0.6)
    S.kid_shoes(23.0, loc=(-0.10, 0.60), kicked=True, mud=0.3, wear=0.4, name="kid23")          # the red stripe again, bigger
    dar = S.daruma("years", fade=0.18); S.at_rest(dar, yaw=0.1)
    S.camera(N, (-0.45, 0.15, 0.24), (0.20, 1.40, 0.06), p1=(-0.42, 0.22, 0.23), lens=30, fstop=4.0, focus=0.55)    # the shoes whole in frame


@shot("15g", 132)
def s15g(N):
    """Wind slams the door: the daruma is thrown almost flat and climbs back up."""
    P, L = S.setup(a, N, "evening", door_open=0.5, sky=0.05)
    S.slippers(dad="kept", dust=0.5)
    S.kid_shoes(23.0, loc=(-0.25, 0.66), kicked=True, mud=0.3)
    S.door_keys(P, [(1, 0.5), (14, 0.5), (20, 0.0)])
    dar = S.daruma("years")
    S.rock(dar, N, kicks=[(20 / 24, 24.0)], phi0=math.pi / 2 + 0.2)
    S.camera(N, (-0.40, 1.60, 0.90), (0.50, 0.65, 0.55), p1=(-0.37, 1.55, 0.88), lens=24, fstop=4.0, focus=1.5,
             shake=lambda f: (0, 0, 0.003 * math.exp(-(f - 20) / 4.0) * math.sin(f * 2.3)) if f >= 20 else (0, 0, 0))


@shot("15h", 132)
def s15h(N):
    """Noon sun on the getabako: the daruma has faded; 26 cm sneakers below. Slow push."""
    P, L = S.setup(a, N, "noon", sky=0.05)
    S.slippers(dad="kept", dust=0.7)
    S.kid_shoes(26.0, loc=(-0.10, 0.58), kicked=True, mud=0.3, wear=0.5)
    dar = S.daruma("years", fade=0.22); S.at_rest(dar, yaw=0.0)
    S.camera(N, (0.38, 0.32, 1.10), FACE, p1=(0.46, 0.46, 1.06), lens=45, fstop=2.8, focus=S.face(dar))


@shot("16", 240)
def s16(N):
    """Late night: teen sneakers kicked off long after 7:10; a thrown bag lands beside the daruma; it falls, rolls along
    the getabako top and rights itself, facing the door again."""
    top = Wd.CAB_TOP
    P, L, dar = fall_scene(N, "s16", "night", 26.0, bag_push((0.81, 1.9, 1.6), (0.81, 0.70, top), (0.72, 0.71, top), 26, 31, size=(0.18, 0.28, 0.16), back=((0.80, 0.66, top), 44)),
                           ("follow", (0.05, 0.18, 0.85), 30, 0.05), age="years")
    L["house"].data.energy = 30.0


@shot("17", 240)
def s17(N):
    """Deep night. A low rumble: the umbrella stand trembles, dust falls, the clock swings; the hall light dies."""
    P, L = S.setup(a, N, "night", sky=0.04, vol=0.01)
    S.slippers(dad="kept", dust=0.5)
    S.kid_shoes(26.0, loc=(-0.10, 0.58), kicked=True)
    dar = S.daruma("quake")
    amp = lambda t: min(1.0, max(0.0, (t - 1.5) / 4.0))
    kicks = [(t, a.qk * amp(t) * (1 if k % 2 == 0 else -1)) for k, t in enumerate(np.arange(1.5, 9.5, a.qp))]
    S.rock(dar, N, kicks=kicks, phi0=0.4)
    st = P["umbrella_stand"]; st.rotation_mode = "XYZ"
    for f in range(1, N + 1):
        t = f / 24; A = amp(t)
        st.rotation_euler = (0.02 * A * math.sin(t * 17), 0.02 * A * math.sin(t * 13 + 1), 0); st.keyframe_insert("rotation_euler", frame=f)
        cl = P["clock"]; cl.rotation_euler = (0.05 * A * math.sin(t * 7), math.pi / 2, 0); cl.keyframe_insert("rotation_euler", frame=f)
    for nm in ("house", "moon"):
        if nm in L:
            e0 = L[nm].data.energy
            for f, e in ((1, e0), (200, e0), (203, e0 * 0.2 if nm == "house" else e0), (205, e0 if nm != "house" else e0 * 0.6), (208, 0.0 if nm == "house" else e0)):
                L[nm].data.energy = e; L[nm].data.keyframe_insert("energy", frame=f)
    Wd.dust_motes(n=160, box_lo=(-0.8, 0.0, 0.3), box_hi=(0.8, 1.6, 2.3), frames=(1, N), seed=17)
    shake = lambda f: tuple(0.007 * amp(f / 24) * math.sin(f * k + s) for k, s in ((2.1, 0), (2.9, 1), (3.7, 2)))
    # on the doll, close: it rocks harder and harder on the getabako while the dust comes down and the hall light dies;
    # the moon through the door glass finds its face
    L["moon_face"] = k3d.light("moon_face", (0.42, 0.06, 1.55), (0.66, 0.80, 1.00), 6.0, kind="SPOT", cone=30, blend=0.6, radius=0.06,
                               color=(0.60, 0.70, 1.0))
    S.camera(N, (0.54, 0.50, 1.03), (0.66, 0.80, 0.98), p1=(0.55, 0.53, 1.02), lens=45, fstop=4.0, focus=S.face(dar), shake=shake)


@shot("18", 168)
def s18(N):
    """Everything falls: shoes, the umbrella stand, the clock; the daruma tumbles off the getabako (Bullet) onto the tile."""
    P, L = S.setup(a, N, "night", sky=0.03, vol=0.02)
    if "house" in L: L["house"].data.energy = 0.0          # the hall light died in 17
    if "moon" in L: L["moon"].data.energy *= 4.0
    S.slippers(dad="kept", dust=0.5)
    shoes = [S.kid_shoes(26.0, loc=(-0.10, 0.58), kicked=False, name="teen")]
    dar = S.daruma("quake"); S.at_rest(dar, yaw=0.15)
    def quake(f):
        if f >= 110: return (0, 0, 0)
        A = min(1.0, f / 24) * (1.0 if f < 96 else (110 - f) / 14); ph = (f % 8) / 8
        saw = ph / 0.25 if ph < 0.25 else 1 - (ph - 0.25) / 0.75
        return (0.028 * A * saw, 0.010 * A * math.sin(f * 1.3 + 1), 0.004 * A * math.sin(f * 2.1))
    def rock_cab(f):                      # the getabako rocks forward on its front edge, more each swing
        A = min(1.0, f / 70) if f < 96 else max(0.0, (110 - f) / 14)
        return 0.17 * A * max(0.0, math.sin(f * 2 * math.pi / 14))
    sim = S.Sim("s18", N); sim.set_colliders(door=True, shake=quake, cab_rock=rock_cab)
    sim.daruma(dar)
    sim.body(P["umbrella_stand"], mass=1.2, step=3)
    sim.run(a.bake)
    # moonlight through the door glass: a cool pool on the tile where it lands (fades with the moon below)
    L["moon_pool"] = k3d.light("moon_pool", (0.20, 0.02, 1.75), (0.35, 0.60, 0.0), 25.0, kind="SPOT", cone=45, blend=0.6, radius=0.08,
                               color=(0.55, 0.66, 1.0))
    for nm in ("moon", "moon_pool"):
        e0 = L[nm].data.energy
        for f, e in ((1, e0), (142, e0), (162, 0.0)):
            L[nm].data.energy = e; L[nm].data.keyframe_insert("energy", frame=f)
    shake = lambda f: (quake(f)[0] * 0.4, quake(f)[1] * 0.4, quake(f)[2] * 0.4)
    follow_cam(N, "s18", (0.05, 0.18, 0.85), lens=30, lag=0.05, focus_obj=S.face(dar))


@shot("22", 192)
def s22(N):
    """Morning after. The navy slippers back on the step, side by side; the daruma on the getabako with a new chip."""
    P, L = S.setup(a, N, "morning", sky=0.08, dust=0.3)
    S.slippers(dad="step", dust=0.6)
    dar = S.daruma("chip"); S.at_rest(dar, yaw=0.35)
    S.camera(N, (0.20, 0.25, 1.15), FACE + Vector((0, 0, -0.01)), p1=(0.36, 0.45, 1.08), lens=40, fstop=2.8, focus=S.face(dar))


def years_after(N, stage):
    P, L = S.setup(a, N, "evening", sky=0.05)
    L["porch"].data.energy = 0.0; L["house"].data.energy = 34.0
    S.slippers(dad="kept", dust=0.6)
    S.kid_shoes(27.5, loc=(0.05, 0.55), yaw=-math.pi / 2, wear=0.55, mud=0.2, name="son")
    if stage >= 2: Pr.pumps_pair("wife", 23.5, (-0.30, 0.58, 0.0), -math.pi / 2, color=(0.30, 0.16, 0.08))
    if stage >= 3: S.kid_shoes(14.0, loc=(-0.12, 0.42), wear=0.1, name="tiny")
    dar = S.daruma("old"); S.at_rest(dar, yaw=0.2)
    if True:                      # one low framing for all three stages: the shoes are the story here
        S.camera(N, (0.45, 0.10, 0.30), (-0.12, 0.55, 0.03), p1=(0.43, 0.13, 0.29), lens=35, fstop=5.6, focus=0.62)
    else:
        S.camera(N, (0.10, 0.05, 0.25), (-0.10, 0.50, 0.04), keys=[(1, (0.10, 0.05, 0.25), (-0.12, 0.48, 0.03)), (40, (0.10, 0.05, 0.25), (-0.12, 0.48, 0.03)),
                 (N, (0.25, 0.20, 0.95), (0.66, 0.80, 1.00))], lens=35, fstop=4.0, focus=S.face(dar))


@shot("23a", 120)
def s23a(N):
    """Years later, evening: the grown son's red-striped sneakers (27.5 cm) on the tile."""
    years_after(N, 1)


@shot("23b", 120)
def s23b(N):
    """A woman's camel heels now stand beside them."""
    years_after(N, 2)


@shot("23c", 120)
def s23c(N):
    """And a child's tiny sneakers (14 cm)."""
    years_after(N, 3)


@shot("25", 96)
def s25(N):
    """7:10: the tiny sneakers skid in and stop toe to toe with the grown son's red-striped shoes."""
    toe_to_toe(N, "son", 14.0)


@shot("26", 96)
def s26(N):
    """The child's small yellow school bag is swung onto the getabako and knocks the old daruma off: it falls and rolls on the
    tile."""
    top = Wd.CAB_TOP
    P, L, dar = fall_scene(N, "s26", "evening", 14.0, bag_push((0.80, 0.30, 1.30), (0.80, 0.80, top + 0.02), (0.60, 0.80, top + 0.02), 14, 24, size=(0.12, 0.16, 0.12), color=(0.62, 0.40, 0.02)),
                           ("follow", (0.0, 0.25, 0.45), 32, 0.05), age="old", door=1.0, slip_dust=0.6)
    if a.ghost:       # it goes by itself: the push is not seen
        bg = bpy.data.objects.get("bag")
        if bg:
            for o in [bg] + list(bg.children_recursive): o.visible_camera = False; o.visible_shadow = False; o.visible_glossy = False; o.visible_diffuse = False


def react(N, era, age, beats, turns=(), yaw=0.0, eye2=0.0, lens=50):
    """the daruma, close, from the side where its lean reads: its own acting beat."""
    P, L = S.setup(a, N, era, sky=0.05, vol=0.02)
    if era == "evening": L["house"].data.energy = 28.0
    S.slippers(dad="step" if age == "new" else "kept", dust=0.0 if age == "new" else 0.6)
    dar = S.daruma(age, eye2=eye2) if age == "old" else S.daruma("new")
    S.perform(dar, N, beats=list(beats), turns=list(turns), yaw=yaw)
    key = k3d.light("dar_key", (0.32, 0.40, 1.45), (0.66, 0.80, 1.02), 9.0, kind="AREA", size=(0.3, 0.3), color=(1.0, 0.66, 0.40))
    k3d.link_light(key, [dar])
    S.camera(N, (0.28, 0.52, 1.05), (0.66, 0.80, 1.00), p1=(0.30, 0.55, 1.045), lens=lens, fstop=2.8, focus=S.face(dar))


@shot("08r", 60)
def s08r(N):
    """7:10, the father home: the daruma hops where it stands, three times, as the boy goes up and up."""
    react(N, "evening", "new", [(0.25, 0.55, 22.0, 0.1), (0.95, 1.25, 22.0, 0.1), (1.65, 1.95, 24.0, 0.1)])


@shot("07r", 72)
def s07r(N):
    """the evening nobody comes: the daruma leans toward the dark door as far as it can, and holds there, trembling."""
    react(N, "evening", "new", [(0.3, 2.9, 24.0, 0.6)])


@shot("26r", 72)
def s26r(N):
    """Years later, 7:10, the son home: the old daruma rocks, harder and harder, toward the edge of the getabako."""
    P, L = S.setup(a, N, "evening", sky=0.05, vol=0.02)
    L["house"].data.energy = 28.0
    S.slippers(dad="kept", dust=0.6)
    dar = S.daruma("old", eye2=0.0)
    S.perform(dar, N, beats=[(0.15, 0.55, a.r26[0], 0.18), (0.75, 1.20, a.r26[1], 0.18), (1.40, 2.0, a.r26[2], 0.2)], yaw=a.r26[3])
    S.camera(N, (0.47, 0.16, 1.00), (0.66, 0.80, 1.01), p1=(0.49, 0.24, 1.003), lens=45, fstop=2.8, focus=S.face(dar))


@shot("28", 192)
def s28(N):
    """A brush enters from the frame edge and paints the old daruma's second eye."""
    paint_eye(N, 2, "old", "evening", 60, 130)


@shot("29a", 120)
def s29a(N):
    """The daruma, two eyes, facing the door: it rocks twice, quick, and settles."""
    P, L = S.setup(a, N, "evening", sky=0.05, vol=0.02)
    L["house"].data.energy = 28.0
    S.slippers(dad="kept", dust=0.6)
    dar = S.daruma("old", eye2=1.0)
    S.perform(dar, N, beats=[(0.7, 1.05, 9.0, 0.12), (1.45, 1.8, 9.0, 0.12)], yaw=0.0)
    S.camera(N, (0.47, 0.16, 1.00), (0.66, 0.80, 1.01), p1=(0.49, 0.24, 1.003), lens=55, fstop=2.0, focus=S.face(dar))


@shot("29b", 120)
def s29b(N):
    """The navy slippers are gone from the step; the red-striped shoes stand on the tile beside the tiny shoes."""
    P, L = S.setup(a, N, "evening", sky=0.05)
    L["house"].data.energy = 40.0; L["house2"].data.energy = 10.0
    S.slippers(dad=None, kid=False)
    S.kid_shoes(27.5, loc=(0.18, 0.55), yaw=-math.pi / 2, wear=0.55, name="son")
    S.kid_shoes(14.0, loc=(-0.08, 0.60), yaw=-math.pi / 2, wear=0.1, name="tiny")
    dar = S.daruma("old", eye2=1.0); S.at_rest(dar, yaw=0.0)
    S.camera(N, (-0.42, 2.05, 1.15), (0.20, 0.70, 0.40), p1=(-0.38, 1.98, 1.13), lens=28, fstop=5.6, focus=1.9)


@shot("30", 264)
def s30(N):
    """January morning: a new small one-eyed daruma beside the old one, and the old one leans toward it. Slow pull back to the
    whole genkan."""
    P, L = S.setup(a, N, "morning", sky=0.08)
    S.slippers(dad=None, kid=False)          # the son wears his father's slippers now (29b)
    S.kid_shoes(27.5, loc=(0.18, 0.55), yaw=-math.pi / 2, wear=0.55, name="son")
    S.kid_shoes(14.0, loc=(-0.08, 0.60), yaw=-math.pi / 2, wear=0.1, name="tiny")
    dar = S.daruma("old", eye2=1.0)
    S.perform(dar, N, beats=[(2.5, 99.0, a.lean30, 1.4)], yaw=-0.85)      # side by side; the old one leans toward the new one
    new = S.daruma("new", name="daruma_small", drawing=2, scale=0.62); S.at_rest(new, base=(0.57, 0.74, Wd.CAB_TOP), yaw=-0.25)
    # pull back toward the door corner, so the two faces stay toward us and the whole genkan opens up below them
    S.camera(N, (0.52, 0.42, 1.02), (0.64, 0.78, 1.00), p1=(0.06, 0.12, 1.45), tg1=(0.56, 0.78, 0.80), lens=28, fstop=4.0,
             focus=S.face(dar), easing="inout")


@shot("32", 288)
def s32(N):
    """Credits ground: the empty genkan at first light, the old daruma and the new one on the getabako far off, dust in
    the light; the camera tracks slowly along the step at slipper height (parallax), the text sits on the dark wall."""
    P, L = S.setup(a, N, "morning", sky=0.08, dust=0.2, vol=0.01)
    S.slippers(dad=None, dust=0.2)
    S.kid_shoes(27.5, loc=(0.05, 0.55), yaw=-math.pi / 2, wear=0.55, mud=0.2, name="son")
    S.kid_shoes(14.0, loc=(-0.12, 0.42), wear=0.1, name="tiny")
    dar = S.daruma("old", eye2=1.0); S.at_rest(dar, yaw=-0.55)          # both faces toward the camera's path: the new one's
    new = S.daruma("new", name="daruma_small", drawing=2, scale=0.62); S.at_rest(new, base=(0.57, 0.74, Wd.CAB_TOP), yaw=-0.80)   # one eye reads
    Wd.dust_motes(n=220, box_lo=(-0.8, 0.0, 0.05), box_hi=(0.8, 1.4, 1.6), frames=(1, N), seed=32)
    S.camera(N, (0.12, 0.22, 1.12), (0.62, 0.76, 1.00), p1=(0.16, 0.28, 1.10), lens=38, fstop=4.0, focus=S.face(dar), easing="linear")


# a first cut measured these shots dark (mean luma 0.01-0.07): exposure lift per shot, in stops, on top of --exposure
EXPO = {"05": 1.2, "06": 1.6, "08": 2.8, "10a": 2.6, "10b": 2.8, "10c": 2.8, "25": 2.6, "11": 3.0, "13": 4.2, "14": 1.2, "14c": 0.4,
        "15a": 4.0, "15b": 4.2, "15e": 2.5, "15f": 4.2, "15g": 1.2, "15h": 3.3, "17": 0.9, "18": 4.2, "23a": 3.2, "23b": 3.2,
        "23c": 2.5, "16": 1.5, "26": 1.3, "28": 0.8, "29a": 0.7, "29b": 1.5, "32": 0.8,
        # the opening read dim and murky: lift the morning macro and the dark stretches
        "01": 1.6, "02": 0.8, "03": 2.6, "04": 1.3, "09": 0.6, "15d": 1.3, "22": 0.8, "30": 0.6, "12m": 1.0, "12n": 1.0, "12p": 0.6}
a.exposure += EXPO.get(a.shot, 0.0)
# draft 1 measured real motion (film-tells) in 28% of the film: near-static pushes read as a still. Every quiet shot now
# also orbits its subject at a steady rate, so near and far move against each other (degrees over the shot, crane in m).
ARC = {"04": (24,), "05": (-14, 0.10), "06": (40, 0.04), "08": (16,), "09": (-30,), "10a": (26,), "10b": (-16,), "10c": (16,),
       "12": (22, 0.05), "13": (-18, 0.02), "14": (40, 0.06), "15a": (25,), "15b": (12, 0.15), "15c": (-24,),
       "15d": (30, 0.06), "15e": (-18,), "15f": (34, 0.05), "15g": (-35, 0.05), "15h": (40, 0.04), "16": (-12,), "17": (26, 0.08),
       "18": (25,), "22": (40, 0.04), "23a": (16,), "23b": (-16,), "23c": (16,), "25": (-16,), "28": (20,), "29a": (-16,),
       "29b": (32, 0.06), "32": (50, 0.06)}
S.ARC = tuple(float(x) for x in a.arc.split(",")) if a.arc else ARC.get(a.shot)
if S.ARC and not S.ARC[0] and len(S.ARC) == 1: S.ARC = None
N, fn = SH[a.shot]
fn(N)
# the kumiko door (set pass) takes much of the noon sun: noon shots measured near-black in an early cut (1:20-1:40)
NOON = {"15a": 4.0, "15b": 4.0, "15c": 3.0, "15f": 3.0, "15h": 3.0}
_nk = a.noon or NOON.get(a.shot, 1.0)
if _nk != 1.0:
    for _o in bpy.data.objects:
        if _o.type == "LIGHT" and _o.name.split(".")[0] in ("sun", "sky"):
            _o.data.energy *= _nk
if a.cam:
    v = [float(x) for x in a.cam.split(",")]
    for o in [o for o in bpy.data.objects if o.type == "CAMERA"]: bpy.data.objects.remove(o, do_unlink=True)
    fo = next((o for o in bpy.data.objects if o.name.endswith("_face") and o.name.startswith("daruma")), None)
    c = S.camera(N, v[0:3], v[3:6], lens=v[6], fstop=v[7] if len(v) > 7 else 2.8, focus=v[8] if len(v) > 8 else (fo if fo else (Vector(v[3:6]) - Vector(v[0:3])).length))
    bpy.context.scene.camera = c
if a.mkey:
    v = [float(x) for x in a.mkey.split(",")]
    pos, tg = (tuple(v[1:4]), tuple(v[4:7])) if len(v) >= 7 else ((0.55, -1.3, 1.95), (0.05, 0.95, 0.15))
    k3d.light("moon_key", pos, tg, v[0], kind="SPOT", cone=55, blend=0.25, radius=0.04, color=(0.55, 0.66, 1.0))
if a.probe:                              # what the camera sees: a 3x3 grid of rays at the first, middle and last frame
    sc = bpy.context.scene; cam = sc.camera
    for f in (1, N // 2, N):
        sc.frame_set(f); dg = bpy.context.evaluated_depsgraph_get()
        o = cam.matrix_world.translation; R = cam.matrix_world.to_3x3()
        hits = []
        for v in (0.3, 0.0, -0.3):
            row = []
            for u in (-0.45, 0.0, 0.45):
                d = (R @ Vector((u, v * 0.5625, -1.0))).normalized()
                ok, loc, nrm, idx, ob, _ = sc.ray_cast(dg, o, d)
                row.append(f"{ob.name[:14]}@{(loc - o).length:.2f}{'*' if ok and nrm.dot(d) > 0 else ''}" if ok else "-")
            hits.append(" | ".join(row))
        print(f"PROBE {a.shot} f{f} cam=({o.x:.2f},{o.y:.2f},{o.z:.2f})\n  " + "\n  ".join(hits))
    print("PROBE lights", {l.name: round(l.data.energy, 1) for l in sc.objects if l.type == "LIGHT"})
S.era_grade(a.shot, a.grade)
if a.ink:
    S.ink(a.ink, tuple(float(x) for x in a.inkc.split(",")))
k3d.render(a)
