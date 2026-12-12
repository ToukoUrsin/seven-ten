"""shot.py: what every shot of "7:10" shares: the set and the light of an era, haze, the family's shoes and slippers in
a state of the story, the daruma in a state of its life, its computed motion (okiagari.py, or a Bullet rigid-body
bake on invisible proxies, cached as sim/<name>.json so every farm machine keys the same motion), and a camera that
breathes (never locked).

Nothing on the daruma is keyed by hand: it is placed at rest, rocked by okiagari.py, or moved by the bake.
"""
import math, json, pathlib
import numpy as np
import bpy, bmesh
import k3d
from mathutils import Vector, Matrix, Quaternion
import world as Wd
import props as Pr
import okiagari
import daruma_geo as DG

FPS = 24
SIM = Wd.FILM / "sim"
DAD_FABRIC = "ph:ribbed_corduroy"   # the father's band: navy corduroy (true scale); per run --dadfab velour, ph:caban, ...
DAD_BED = "ph:terry_cloth"          # his footbed: terry (None = DAD_FABRIC)
NAVY, BEIGE, YELLOW = (0.030, 0.035, 0.068), (0.36, 0.30, 0.22), (0.75, 0.55, 0.08)   # navy washed greyer by the years
DAD_PIPING = (0.040, 0.043, 0.056)  # the binding tape, a dusty grey-navy
STEP_Z = Wd.STEP_Z
HOME = Wd.DARUMA_HOME
COM_Z = 0.018                       # the clay weight: centre of mass this far above the bottom pole (Bullet: rises from its side in ~1 s)


# ---------------------------------------------------------------- set, light, haze
def setup(a, N, era="evening", door_open=0.0, dust=0.0, sky=0.06, vol=0.0, outside=True, exposure=None):
    k3d.studio(frames=(1, N), exposure=a.exposure if exposure is None else exposure, look="punchy", bloom=0.10)
    k3d.sky_fill(sky, (0.10, 0.14, 0.32))
    P = Wd.genkan(door_open=door_open, dust=dust)
    for n in bpy.data.materials["cab_wood"].node_tree.nodes:     # the getabako top: oiled, dull
        if n.type == "MAP_RANGE": n.inputs[3].default_value, n.inputs[4].default_value = 0.62, 0.88
        if n.type == "BSDF_PRINCIPLED": n.inputs["Coat Weight"].default_value = 0.0
    for m in ("alu", "alu_dark"):
        n = next(n for n in bpy.data.materials[m].node_tree.nodes if n.type == "BSDF_PRINCIPLED"); n.inputs["Roughness"].default_value = 0.55
    L = Wd.lights(era, door_open)
    if outside:
        Wd.exterior(era)
        if era in ("noon", "morning"):                      # daylight beyond the door, not dusk
            cr = next(n for n in bpy.data.materials["sky_backdrop"].node_tree.nodes if n.type == "VALTORGB").color_ramp
            for e, c in zip(cr.elements, ((0.55, 0.58, 0.60, 1), (0.50, 0.62, 0.78, 1), (0.40, 0.55, 0.85, 1))): e.color = c
            next(n for n in bpy.data.materials["sky_backdrop"].node_tree.nodes if n.type == "EMISSION").inputs["Strength"].default_value = 3.0
    if vol > 0: haze(vol)
    return P, L


def haze(vol, lo=(-0.89, -1.5, 0.0), hi=(0.89, 3.1, 2.39), aniso=0.35, noise=0.0, color=(1, 1, 1)):
    mv = bpy.data.materials.new("haze"); mv.use_nodes = True; nt = mv.node_tree; nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial"); v = nt.nodes.new("ShaderNodeVolumePrincipled")
    v.inputs["Anisotropy"].default_value = aniso; v.inputs["Color"].default_value = (*color, 1)
    if noise > 0:
        nz = nt.nodes.new("ShaderNodeTexNoise"); nz.inputs["Scale"].default_value = 3.0; nz.inputs["Detail"].default_value = 3.0
        mm = nt.nodes.new("ShaderNodeMath"); mm.operation = "MULTIPLY"; mm.inputs[1].default_value = vol * noise
        nt.links.new(nz.outputs[0], mm.inputs[0]); nt.links.new(mm.outputs[0], v.inputs["Density"])
    else:
        v.inputs["Density"].default_value = vol
    nt.links.new(v.outputs[0], out.inputs["Volume"])
    return k3d.solid_box("haze", lo, hi, material=mv)


def door_keys(P, keys):
    """keys: [(frame, open 0..1)], eased between."""
    d = P["door"]
    f0, f1 = keys[0][0], keys[-1][0]
    for f in range(f0, f1 + 1):
        d.location.x = -0.86 * _interp(keys, f); d.keyframe_insert("location", frame=f)


def _interp(keys, f, easing="inout"):
    if f <= keys[0][0]: return keys[0][1]
    for (f0, v0), (f1, v1) in zip(keys, keys[1:]):
        if f0 <= f <= f1:
            u = float(k3d.ease((f - f0) / max(1, f1 - f0), easing)); return v0 + (v1 - v0) * u
    return keys[-1][1]


def clock(P, N, hh, mm, ss=0.0, run=True):
    Wd.set_clock(P, 1, hh, mm, ss)
    if run: Wd.set_clock(P, N, hh, mm, ss + (N - 1) / FPS)


def lamp_off(L):
    for o in L.values():
        if hasattr(o, "data") and o.data is not None: o.data.energy = 0.0


# ---------------------------------------------------------------- the family (shoes and slippers)
def slippers(dad="step", mum=True, kid=True, dust=0.0, dad_dust=None):
    """dad: 'step' (on the step, toes in) | 'kept' (moved to the back of the step, side by side) | None."""
    dd = dust if dad_dust is None else dad_dust
    if dad == "step": Pr.slipper_pair("sl_dad", NAVY, (0.15, 1.33, STEP_Z), size_cm=27.0, dust=dd, wear=0.8, crease=1.0, material=DAD_FABRIC, bed_material=DAD_BED, piping=DAD_PIPING)
    if dad == "kept": Pr.slipper_pair("sl_dad", NAVY, (0.62, 1.64, STEP_Z), yaw=math.pi, size_cm=27.0, dust=dd, wear=0.8, crease=1.0, material=DAD_FABRIC, bed_material=DAD_BED, piping=DAD_PIPING)
    if mum: Pr.slipper_pair("sl_mum", BEIGE, (-0.22, 1.33, STEP_Z), size_cm=24.0, dust=dust)
    if kid: Pr.slipper_pair("sl_kid", YELLOW, (-0.52, 1.30, STEP_Z), size_cm=17.0, dust=dust)


def kid_shoes(size, loc=(-0.25, 0.80), yaw=-math.pi / 2, kicked=False, wear=0.2, mud=0.0, name="kid"):
    """the boy's red-striped sneakers: the same model every year, a size bigger (14 .. 27.5 cm)."""
    return Pr.sneaker_pair(name, size, (loc[0], loc[1], 0.0), yaw, kicked=kicked, wear=wear, mud=mud)


def dad_shoes(loc=(0.20, 0.55), yaw=-math.pi / 2, wear=0.3, name="dad"):
    return Pr.leather_pair(name, 27.0, (loc[0], loc[1], 0.0), yaw, wear=wear, color="black")


def walk_pair(root_L, root_R, path, f0, f1, stride=0.09, lift=0.025, yaw=None):
    """two shoe roots walking (an invisible small child): feet alternate along the xy path from f0 to f1."""
    P = np.array(path, float); seg = np.linalg.norm(np.diff(P, axis=0), axis=1); Lt = seg.sum()
    cum = np.concatenate([[0], np.cumsum(seg)])
    def at(d):
        i = min(len(seg) - 1, max(0, np.searchsorted(cum, d, side="right") - 1)); u = (d - cum[i]) / max(seg[i], 1e-9)
        return P[i] + (P[i + 1] - P[i]) * u, math.atan2(*(P[i + 1] - P[i])[::-1])
    nsteps = max(1, int(Lt / stride))
    for f in range(f0, f1 + 1):
        u = (f - f0) / max(1, f1 - f0); s = u * (nsteps + 0.5)          # +0.5: the trailing foot lands too (it hung in the air)
        for k, (o, side) in enumerate(((root_L, 1), (root_R, -1))):
            ph = s - k * 0.5                                   # the feet half a step apart
            st = math.floor(ph); fr = ph - st
            d = min(Lt, max(0.0, (st + float(k3d.ease(fr, "inout")) if ph > 0 else 0.0) * stride / 1.0 * 1.0))
            xy, yw = at(min(Lt, d))
            nrm = np.array([-math.sin(yw), math.cos(yw)]) * side * 0.035
            o.location = (xy[0] + nrm[0], xy[1] + nrm[1], lift * math.sin(math.pi * fr) if 0 < ph < nsteps else 0.0)
            o.rotation_euler = (0, 0, (yaw if yaw is not None else yw))
            o.keyframe_insert("location", frame=f); o.keyframe_insert("rotation_euler", frame=f)


# ---------------------------------------------------------------- the daruma
def daruma(age="new", eye2=0.0, name="daruma", **kw):
    """age: 'new' (shots 1-14), 'years' (15-16, fading), 'quake' (17-21), 'chip' (22), 'old' (23-30: faded pink,
    chipped). kw overrides."""
    st = dict(new=dict(fade=0.0, wear=0.03, chip=0.0), years=dict(fade=0.12, wear=0.08, chip=0.0),
              quake=dict(fade=0.15, wear=0.10, chip=0.0), chip=dict(fade=0.17, wear=0.10, chip=1.0),
              old=dict(fade=0.30, wear=0.15, chip=1.0))[age]          # one doll, recognisably the same red to the end
    st.update(kw)
    return Wd.daruma(name=name, eye1=st.pop("eye1", 1.0), eye2=eye2, **st)


def okiD():
    return okiagari.Daruma(R=DG.R_ROCK, d=DG.R_ROCK - (DG.R - DG.D_COM))


def rock(dar, N, base=HOME, yaw=0.0, th0=0.0, w0=0.0, kicks=(), phi0=math.pi / 2, release_t=0.0, start=1, yaw_amp=0.05):
    """okiagari: rest, rocking, self-righting from th0 (radians of tilt), kicks [(t, dw)] from the floor."""
    D = okiD()
    track = D.simulate(th0, w0, (N - start) / FPS, fps=FPS, kicks=kicks, release_t=release_t)
    poses = okiagari.pose(D, track, phi0=phi0, yaw_rate=0.0, yaw_amp=yaw_amp)
    Wd.place_daruma(dar, poses, start=start, base=base, yaw=yaw)
    return track


def perform(dar, N, beats=(), turns=(), base=HOME, yaw=0.0, phi0=-math.pi / 2, start=1, ease=0.35, give=0.8, kicks=()):
    """the daruma acts. beats [(t0, t1, lean_deg[, ease_s])]: from t0 to t1 it pushes itself toward a lean of lean_deg along phi0
    (-pi/2 = toward its face), eased in and out over ease seconds, as a torque on the same rolling model (okiagari.py), so
    its weight, overshoot and rocking stay physical; when a beat ends it is let go and rocks back by itself.
    turns [(t0, t1, dyaw_deg)]: it turns on its bottom pole by dyaw, eased. give: damping of its own effort (1 = critical)."""
    D = okiD()
    k = D.m * 9.81 * D.d
    Mi = D.m * (D.R - D.d) ** 2 + D.I
    cact = give * 2.0 * math.sqrt(k * Mi)
    def env(t, t0, t1, ease):
        a = min(1.0, max(0.0, (t - t0) / ease)); b = min(1.0, max(0.0, (t1 - t) / ease))
        a = a * a * (3 - 2 * a); b = b * b * (3 - 2 * b)
        return min(a, b)
    def drive(t, th, w):
        e = 0.0
        for b in beats:
            t0, t1, lean = b[:3]; v = env(t, t0, t1, b[3] if len(b) > 3 else ease)
            if v > 0.0: e += v * (k * math.sin(math.radians(lean)) - cact * w)
        return e
    track = D.simulate(0.0, 0.0, (N - start) / FPS, fps=FPS, kicks=list(kicks), drive=drive)
    poses = okiagari.pose(D, track, phi0=phi0, yaw_rate=0.0, yaw_amp=0.0)
    def yaw_at(f):
        t = (f - start) / FPS; y = yaw
        for t0, t1, d in turns:
            u = min(1.0, max(0.0, (t - t0) / max(1e-6, t1 - t0))); y += math.radians(d) * u * u * (3 - 2 * u)
        return y
    Wd.place_daruma(dar, poses, start=start, base=base, yaw=yaw_at)
    return track


def at_rest(dar, base=HOME, yaw=0.0):
    dar.location = base; dar.rotation_quaternion = Quaternion((0, 0, 1), yaw)


# ---------------------------------------------------------------- rigid bodies (Bullet), baked once to JSON
def _hull_obj(name, V):
    me = bpy.data.meshes.new(name); bm = bmesh.new()
    for v in V: bm.verts.new(tuple(v))
    bmesh.ops.convex_hull(bm, input=bm.verts)
    bm.to_mesh(me); bm.free()
    o = bpy.data.objects.new(name, me); bpy.context.scene.collection.objects.link(o)
    o.hide_render = True
    return o


def _pts_world(o, step=1):
    pts = []
    for c in [o] + list(o.children_recursive):
        if c.type != "MESH": continue
        M = c.matrix_world; n = len(c.data.vertices); a = np.empty(n * 3, np.float32); c.data.vertices.foreach_get("co", a)
        a = a.reshape(-1, 3)[::max(1, step)]
        pts.append(np.array([tuple(M @ Vector(v)) for v in a]))
    return np.concatenate(pts)


def _rb(o, kind="ACTIVE", mass=0.1, friction=0.6, bounce=0.1, shape="CONVEX_HULL", margin=0.0006, damp=(0.04, 0.10), kinematic=False):
    bpy.context.view_layer.objects.active = o
    for s in bpy.context.selected_objects: s.select_set(False)
    o.select_set(True)
    bpy.ops.rigidbody.object_add(type=kind)
    r = o.rigid_body; r.collision_shape = shape; r.mass = mass; r.friction = friction; r.restitution = bounce
    r.use_margin = True; r.collision_margin = margin; r.linear_damping, r.angular_damping = damp
    r.kinematic = kinematic
    return r


class Sim:
    """sim = Sim("s15a", N); sim.daruma(dar); sim.body(obj, mass); sim.kinematic(proxy) ...; sim.run(a.bake)
    The bake runs once (--bake) and writes sim/<name>.json; renders read the JSON."""
    def __init__(self, name, N, start=1):
        self.name, self.N, self.start = name, N, start
        self.items = []          # (target object, proxy, rest matrices)
        self.colliders = []
        self.path = SIM / (name + ".json")

    def daruma(self, dar, mass=0.12, friction=0.55, bounce=0.18, damp=(0.05, 0.16)):
        bpy.context.view_layer.update()
        V, _, _ = DG.grid(NU=64, NZ=120)
        V = V * np.array(dar.scale)
        V = V - np.array([0, 0, COM_Z])                      # proxy origin at the centre of mass
        Mw = dar.matrix_world.copy()
        px = _hull_obj(dar.name + "_rb", V)
        px.matrix_world = Mw @ Matrix.Translation((0, 0, COM_Z * dar.scale[2]))
        self.items.append((dar, px, dict(mass=mass, friction=friction, bounce=bounce, damp=damp)))
        return px

    def body(self, o, mass=0.3, friction=0.7, bounce=0.05, step=7, damp=(0.06, 0.12)):
        bpy.context.view_layer.update()
        W = _pts_world(o, step)
        c = W.mean(0)
        px = _hull_obj(o.name + "_rb", W - c); px.location = Vector(c)
        self.items.append((o, px, dict(mass=mass, friction=friction, bounce=bounce, damp=damp)))
        return px

    def collider(self, lo, hi, name="col", friction=0.6, keys=None):
        """an invisible static box; keys(frame) -> (dx, dy, dz) makes it a kinematic shaker (the quake)."""
        o = k3d.solid_box(name, lo, hi); o.hide_render = True
        self.colliders.append((o, friction, keys, False))
        return o

    def pusher(self, o, friction=0.6):
        """a visible object moved by its own keys (a thrown bag): kinematic in the bake, kept afterwards."""
        self.colliders.append((o, friction, "anim", True))
        return o

    def set_colliders(self, door=True, shake=None, cab_rock=None):
        """cab_rock(frame) -> radians: the getabako rocks forward on its front edge (a quake big enough to see); the
        visible getabako and what stands on it rock with its collider."""
        C = self.collider
        cab_keys = shake
        if cab_rock:
            piv = Vector((0.55, 0.55, 0.0))
            def cab_keys(f, _s=shake):
                d = Vector(_s(f)) if _s else Vector((0, 0, 0))
                return ("M", Matrix.Translation(d + piv) @ Matrix.Rotation(-cab_rock(f), 4, "Y") @ Matrix.Translation(-piv))
            names = [o.name for o in bpy.data.objects if o.parent is None and o.type == "MESH" and (o.name.startswith(("getabako", "pull", "key_tray", "bud_vase", "twig"))
                     or (o.name.startswith(("Cube", "Torus")) and 0.7 < o.location.x < 0.9 and o.location.z > 0.9))]
            names += [o.name for o in bpy.data.objects if o.name == "twig"]
            for nm in set(names):
                o = bpy.data.objects[nm]; M0 = o.matrix_world.copy(); o.rotation_mode = "QUATERNION"
                for f in range(self.start, self.start + self.N + 1):
                    M = cab_keys(f)[1] @ M0; loc, rot, _s = M.decompose()
                    o.location = loc; o.rotation_quaternion = rot
                    o.keyframe_insert("location", frame=f); o.keyframe_insert("rotation_quaternion", frame=f)
        C((-0.9, -0.05, -0.2), (0.9, Wd.STEP_Y, 0.0), "c_tile", 0.7, shake)
        C((-0.9, Wd.STEP_Y, -0.2), (0.9, Wd.STEP_Y + 0.13, STEP_Z), "c_step", 0.6, shake)
        C((-0.9, Wd.STEP_Y + 0.13, -0.2), (0.9, 3.2, STEP_Z - 0.0005), "c_floor", 0.6, shake)
        C((0.55, 0.06, 0.0), (0.90, 1.02, Wd.CAB_TOP - 0.025), "c_cab", 0.6, cab_keys)
        C((0.53, 0.04, Wd.CAB_TOP - 0.025), (0.90, 1.04, Wd.CAB_TOP), "c_cabtop", 0.55, cab_keys)
        C((-1.0, -0.05, 0.0), (-0.90, 3.2, 2.4), "c_wallL", 0.5, shake); C((0.90, -0.05, 0.0), (1.0, 3.2, 2.4), "c_wallR", 0.5, shake)
        if door: C((-0.9, -0.08, 0.0), (0.9, 0.0, 2.0), "c_door", 0.5, shake)
        C((0.73, 0.88, Wd.CAB_TOP), (0.83, 1.03, Wd.CAB_TOP + 0.02), "c_tray", 0.5, cab_keys)
        C((0.81, 0.94, Wd.CAB_TOP), (0.87, 1.00, Wd.CAB_TOP + 0.13), "c_vase", 0.5, cab_keys)

    def run(self, bake=False):
        if self.path.exists() and not bake:
            data = json.loads(self.path.read_text())
        else:
            data = self._simulate()
            SIM.mkdir(parents=True, exist_ok=True); self.path.write_text(json.dumps(data))
        self._apply(data)
        for o, px, _ in self.items: bpy.data.objects.remove(px, do_unlink=True)
        for o, _, _, keep in self.colliders:
            if not keep: bpy.data.objects.remove(o, do_unlink=True)
        return data

    def _simulate(self):
        sc = bpy.context.scene
        if sc.rigidbody_world is None: bpy.ops.rigidbody.world_add()
        w = sc.rigidbody_world
        w.substeps_per_frame = 40; w.solver_iterations = 40
        w.point_cache.frame_start = self.start; w.point_cache.frame_end = self.start + self.N
        for o, fr, keys, keep in self.colliders:
            _rb(o, "PASSIVE", friction=fr, shape="CONVEX_HULL" if keep else "BOX", margin=0.0004, kinematic=keys is not None)
            if callable(keys):
                M0 = o.matrix_world.copy(); o.rotation_mode = "QUATERNION"
                for f in range(self.start, self.start + self.N + 1):
                    k = keys(f)
                    M = k[1] @ M0 if (len(k) == 2 and k[0] == "M") else Matrix.Translation(Vector(k)) @ M0
                    loc, rot, _s = M.decompose(); o.location = loc; o.rotation_quaternion = rot
                    o.keyframe_insert("location", frame=f); o.keyframe_insert("rotation_quaternion", frame=f)
        for o, px, p in self.items:
            r = _rb(px, "ACTIVE", mass=p["mass"], friction=p["friction"], bounce=p["bounce"], damp=p["damp"])
            if p.get("hold"):                          # held still (kinematic) until this frame, then let go
                r.kinematic = True; r.keyframe_insert("kinematic", frame=self.start)
                if p["hold"] <= self.start + self.N:
                    r.kinematic = False; r.keyframe_insert("kinematic", frame=p["hold"])
        out = {px.name: [] for _, px, _ in self.items}
        for f in range(self.start, self.start + self.N + 1):
            sc.frame_set(f)
            for _, px, _ in self.items:
                M = px.matrix_world; q = M.to_quaternion(); t = M.translation
                out[px.name].append([f, t.x, t.y, t.z, q.w, q.x, q.y, q.z])
        bpy.ops.rigidbody.world_remove()
        for k, tr in out.items():
            def tilt(r): return round(math.degrees(Quaternion(r[4:8]).to_matrix().col[2].angle(Vector((0, 0, 1)))), 1)
            print("SIM", self.name, k, "path", [(r[0], round(r[1], 3), round(r[2], 3), round(r[3], 3), tilt(r)) for r in tr[::12]])
        return out

    def _apply(self, data):
        for o, px, _ in self.items:
            tr = data[px.name]
            Mp0 = Matrix.Translation(tr[0][1:4]) @ Quaternion(tr[0][4:8]).to_matrix().to_4x4()
            bpy.context.view_layer.update()
            Mo0 = o.matrix_world.copy()
            rel = Mp0.inverted() @ Mo0
            o.rotation_mode = "QUATERNION"
            for row in tr:
                Mp = Matrix.Translation(row[1:4]) @ Quaternion(row[4:8]).to_matrix().to_4x4()
                M = Mp @ rel
                if o.parent is not None: M = o.parent.matrix_world.inverted() @ M
                loc, rot, _s = M.decompose()
                o.location = loc; o.rotation_quaternion = rot
                o.keyframe_insert("location", frame=row[0]); o.keyframe_insert("rotation_quaternion", frame=row[0])


# ---------------------------------------------------------------- the camera
def _hand(t, amp, seed):
    return amp * (math.sin(t * 0.83 + seed) * 0.6 + math.sin(t * 1.91 + 2 * seed) * 0.3 + math.sin(t * 3.7 + 3 * seed) * 0.1)


ARC = None   # (degrees, crane_m): the camera also orbits its target at a steady rate over the shot (parallax), set per shot by film.py


def camera(N, p0, tg0, p1=None, tg1=None, lens=35, fstop=2.8, focus=None, amp=0.002, easing="inout", keys=None, shake=None):
    """a camera that is never locked: eased move p0->p1 / tg0->tg1 with a breathing drift. keys: [(frame, pos, target)]
    overrides the two-point move. shake(frame) -> (dx, dy, dz) adds a jolt. focus: object, or distance in metres."""
    p0, tg0 = Vector(p0), Vector(tg0); p1 = Vector(p1) if p1 else p0; tg1 = Vector(tg1) if tg1 else tg0
    cam = k3d.camera(pos=tuple(p0), target=tuple(tg0), lens=lens, fstop=fstop)
    cam.data.dof.use_dof = focus is not None; cam.data.dof.aperture_fstop = fstop
    if isinstance(focus, (int, float)): cam.data.dof.focus_distance = float(focus)
    elif focus is not None: cam.data.dof.focus_object = focus
    cam.rotation_mode = "QUATERNION"
    for f in range(1, N + 1):
        t = (f - 1) / FPS
        if keys:
            pos = Vector(_vinterp([(k[0], k[1]) for k in keys], f, easing)); tg = Vector(_vinterp([(k[0], k[2]) for k in keys], f, easing))
        else:
            u = float(k3d.ease((f - 1) / max(1, N - 1), easing)); pos = p0.lerp(p1, u); tg = tg0.lerp(tg1, u)
        if ARC:
            ul = (f - 1) / max(1, N - 1) - 0.5
            pos = tg + Matrix.Rotation(math.radians(ARC[0] * ul), 3, "Z") @ (pos - tg) + Vector((0, 0, (ARC[1] if len(ARC) > 1 else 0.0) * ul))
        pos = pos + Vector((_hand(t, amp, 1), _hand(t, amp * 0.8, 2), _hand(t, amp * 0.8, 3)))
        if shake: pos = pos + Vector(shake(f))
        cam.location = pos; cam.rotation_quaternion = k3d.look_at_quat(pos, tg, roll=_hand(t, amp * 2.0, 4))
        cam.keyframe_insert("location", frame=f); cam.keyframe_insert("rotation_quaternion", frame=f)
    return cam


def _vinterp(keys, f, easing):
    if f <= keys[0][0]: return keys[0][1]
    for (f0, v0), (f1, v1) in zip(keys, keys[1:]):
        if f0 <= f <= f1:
            u = float(k3d.ease((f - f0) / max(1, f1 - f0), easing)); return Vector(v0).lerp(Vector(v1), u)
    return keys[-1][1]


def face(dar):
    return bpy.data.objects[dar.name + "_face"]


# ---------------------------------------------------------------- tools that enter from the frame edge alone
def brush(name="fude"):
    """a calligraphy brush: bamboo handle, black hair tip loaded with sumi. Origin at the tip, handle along +Z."""
    bam = Wd.simple(name + "_bamboo", (0.55, 0.42, 0.22), rough=0.35, coat=0.3)
    hair = Wd.simple(name + "_hair", (0.010, 0.009, 0.009), rough=0.25, coat=0.6)
    root = bpy.data.objects.new(name, None); bpy.context.scene.collection.objects.link(root); root.rotation_mode = "QUATERNION"
    bpy.ops.mesh.primitive_cone_add(vertices=32, radius1=0.0048, radius2=0.0001, depth=0.026, location=(0, 0, 0.013))
    t = bpy.context.active_object; t.rotation_euler = (math.pi, 0, 0); t.data.materials.append(hair); t.parent = root
    bpy.ops.object.shade_smooth()
    bpy.ops.mesh.primitive_cylinder_add(vertices=32, radius=0.0052, depth=0.012, location=(0, 0, 0.031))
    f = bpy.context.active_object; f.data.materials.append(Wd.simple(name + "_ferrule", (0.04, 0.03, 0.02), rough=0.4)); f.parent = root
    bpy.ops.mesh.primitive_cylinder_add(vertices=32, radius=0.0042, depth=0.20, location=(0, 0, 0.137))
    h = bpy.context.active_object; h.data.materials.append(bam); h.parent = root
    bpy.ops.object.shade_smooth()
    return root


def crayon(name="crayon", color=(0.70, 0.05, 0.04)):
    """a wax crayon in a paper wrapper; origin at the worn tip, body along +Z."""
    wax = Wd.simple(name + "_wax", color, rough=0.55)
    pap = Wd.simple(name + "_paper", (0.55, 0.06, 0.05), rough=0.8)          # the wrapper is printed in the crayon's colour
    root = bpy.data.objects.new(name, None); bpy.context.scene.collection.objects.link(root); root.rotation_mode = "QUATERNION"
    bpy.ops.mesh.primitive_cone_add(vertices=24, radius1=0.0045, radius2=0.0022, depth=0.008, location=(0, 0, 0.004))
    t = bpy.context.active_object; t.rotation_euler = (math.pi, 0, 0); t.data.materials.append(wax); t.parent = root
    bpy.ops.mesh.primitive_cylinder_add(vertices=24, radius=0.0045, depth=0.075, location=(0, 0, 0.0455))
    b = bpy.context.active_object; b.data.materials.append(pap); b.parent = root
    return root



def hand_shadow(brush, eye, side, f_touch, energy=6.0, off=(-0.020, -0.004, -0.014), name="hand"):
    """the hand that holds the brush, seen only as its shadow on the doll: a cut-out card (tools/gen_sil.py, invisible to
    the camera) carried by the brush, and a small warm lamp beyond it that throws the hand onto the face beside the eye."""
    import json
    b = json.loads((Wd.TEX / "sil.json").read_text())["hand"]
    sc = bpy.context.scene; sc.frame_set(f_touch)
    M = brush.matrix_world.copy()
    face = Vector(eye) + Vector((off[0] * side, off[1], off[2]))
    A = M @ Vector((0.0, 0.0, 0.15))                                # the grip, on the handle
    lamp = face + (A - face) * 3.2
    w = M.inverted().to_3x3() @ (lamp - A)                          # the card faces the lamp: spin it about the handle
    phi = math.atan2(-w.x, w.y)
    piv = bpy.data.objects.new(name + "_piv", None); sc.collection.objects.link(piv); piv.parent = brush
    piv.rotation_euler = (0.0, 0.0, phi)
    if (M.to_3x3() @ Vector((math.cos(phi), math.sin(phi), 0.0))).z < 0:    # the forearm rises away from the doll
        piv.rotation_euler = (0.0, 0.0, phi + math.pi)
    me = bpy.data.meshes.new("sil_" + name)
    me.from_pydata([(b["x0"], 0, b["z0"]), (b["x1"], 0, b["z0"]), (b["x1"], 0, b["z1"]), (b["x0"], 0, b["z1"])], [], [(0, 1, 2, 3)])
    uv = me.uv_layers.new()
    for li, (u, v) in enumerate(((0, 0), (1, 0), (1, 1), (0, 1))): uv.data[li].uv = (u, v)
    o = bpy.data.objects.new(me.name, me); sc.collection.objects.link(o); o.parent = piv
    m = bpy.data.materials.new(me.name); m.use_nodes = True; nt = m.node_tree; nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial"); mix = nt.nodes.new("ShaderNodeMixShader")
    tr = nt.nodes.new("ShaderNodeBsdfTransparent"); df = nt.nodes.new("ShaderNodeBsdfDiffuse")
    df.inputs["Color"].default_value = (0.02, 0.02, 0.02, 1.0)
    tx = nt.nodes.new("ShaderNodeTexImage"); tx.image = bpy.data.images.load(str(Wd.TEX / ("sil_%s.png" % name)))
    tx.image.colorspace_settings.name = "Non-Color"; tx.extension = "CLIP"
    nt.links.new(tx.outputs["Color"], mix.inputs["Fac"]); nt.links.new(tr.outputs[0], mix.inputs[1])
    nt.links.new(df.outputs[0], mix.inputs[2]); nt.links.new(mix.outputs[0], out.inputs["Surface"])
    o.data.materials.append(m); o.visible_camera = False; o.visible_glossy = False
    ld = bpy.data.lights.new(name + "_lamp", "SPOT"); ld.energy = energy; ld.color = (1.0, 0.80, 0.58)
    ld.shadow_soft_size = 0.006; ld.spot_size = math.radians(50); ld.spot_blend = 0.6
    lo = bpy.data.objects.new(name + "_lamp", ld); sc.collection.objects.link(lo); lo.location = lamp
    lo.rotation_euler = (face - lamp).to_track_quat("-Z", "Y").to_euler()
    return o, lo


def tool_path(o, keys, easing="inout"):
    """keys: [(frame, tip position, direction the body points)]."""
    f0, f1 = keys[0][0], keys[-1][0]
    for f in range(f0, f1 + 1):
        p = _vinterp([(k[0], k[1]) for k in keys], f, easing); d = Vector(_vinterp([(k[0], k[2]) for k in keys], f, easing)).normalized()
        o.location = p; o.rotation_quaternion = Vector((0, 0, 1)).rotation_difference(d)
        o.keyframe_insert("location", frame=f); o.keyframe_insert("rotation_quaternion", frame=f)


def keyval(dar, node_name, keys):
    m = dar.active_material; n = m.node_tree.nodes[node_name]
    for f, v in keys:
        n.outputs[0].default_value = v; n.outputs[0].keyframe_insert("default_value", frame=f)


def schoolbag(name="bag", color=(0.20, 0.025, 0.02), size=(0.26, 0.18, 0.30)):
    """a randoseru-like hard school bag (box with rounded edges, flap, two buckles), deep red leather."""
    m = Wd.simple(name + "_leather", color, rough=0.42, coat=0.25)
    w, d, h = size
    o = k3d.solid_box(name, (-w / 2, -d / 2, 0.0), (w / 2, d / 2, h), material=m, bevel=0.03)
    o.rotation_mode = "QUATERNION"
    inv = Matrix.Translation(o.location).inverted()       # solid_box puts its origin at its centre: keep the parts where drawn
    # the flap: a slightly bigger rounded lid over the top and down most of the front (-y), a steel clasp at its end,
    # two shoulder straps on the back: the randoseru silhouette
    fm = Wd.simple(name + "_flap", tuple(c * 1.4 for c in color), rough=0.25, coat=0.8)
    flap = k3d.solid_box(name + "_flap", (-w / 2 - 0.006, -d / 2 - 0.008, h - 0.012), (w / 2 + 0.006, d / 2 + 0.006, h + 0.008), material=fm, bevel=0.012)
    flap.parent = o; flap.matrix_parent_inverse = inv
    front = k3d.solid_box(name + "_lid", (-w / 2 - 0.006, -d / 2 - 0.012, h * 0.28), (w / 2 + 0.006, -d / 2 - 0.002, h + 0.004), material=fm, bevel=0.014)
    front.parent = o; front.matrix_parent_inverse = inv
    steel = Wd.simple(name + "_clasp", (0.75, 0.74, 0.70), rough=0.2, metal=1.0)
    cl = k3d.solid_box(name + "_clasp", (-0.018, -d / 2 - 0.018, h * 0.30), (0.018, -d / 2 - 0.010, h * 0.36), material=steel, bevel=0.003)
    cl.parent = o; cl.matrix_parent_inverse = inv
    for sx in (-1, 1):
        st = k3d.solid_box(name + "_strap%d" % sx, (sx * w * 0.28 - 0.014, d / 2, h * 0.15), (sx * w * 0.28 + 0.014, d / 2 + 0.035, h * 0.92), material=m, bevel=0.010)
        st.parent = o; st.matrix_parent_inverse = inv
    return o


def ball(name="ball", r=0.105):
    """a worn football: CC0 Poly Haven 'football', origin at its centre, radius r (a plain white sphere read as an egg)."""
    parts = sorted([o for o in Wd.ph_model("football", None).values() if o.type == "MESH"], key=lambda q: -len(q.data.vertices))
    o = parts[0]
    for q in parts[1:]: bpy.data.objects.remove(q, do_unlink=True)        # the file holds a second copy (LOD/variant)
    bpy.ops.object.select_all(action="DESELECT"); o.select_set(True); bpy.context.view_layer.objects.active = o
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    bpy.ops.object.origin_set(type="ORIGIN_GEOMETRY", center="BOUNDS")
    k = 2 * r / max(o.dimensions); o.scale = (k, k, k)
    o.name = name; o.location = (0, 0, r); o.rotation_mode = "QUATERNION"
    return o


def ink(width, color=(0.05, 0.035, 0.03)):
    """Freestyle ink lines over the path-traced frame: silhouettes, creases and borders in a warm sumi, width in px at 100%
    (scaled with the render size), with a slight hand wobble and taper. Objects the camera never sees get no line."""
    sc = bpy.context.scene; r = sc.render
    r.use_freestyle = True
    r.line_thickness_mode = "ABSOLUTE"
    r.line_thickness = 1.0
    off = bpy.data.collections.get("ink_off") or bpy.data.collections.new("ink_off")
    if off.name not in sc.collection.children: sc.collection.children.link(off)
    for o in list(sc.objects):
        hidden = (not o.visible_camera) or o.hide_render or o.type not in ("MESH", "CURVE") or o.name.startswith(("dust", "mote"))
        if hidden and o.name not in off.objects: off.objects.link(o)
    vl = bpy.context.view_layer; fs = vl.freestyle_settings
    fs.crease_angle = math.radians(128)
    for ls in list(fs.linesets): fs.linesets.remove(ls)
    ls = fs.linesets.new("ink")
    ls.select_by_visibility = True; ls.visibility = "VISIBLE"
    ls.select_by_edge_types = True
    ls.select_silhouette = True; ls.select_border = True; ls.select_crease = True; ls.select_contour = True
    ls.select_by_collection = True; ls.collection = off; ls.collection_negation = "EXCLUSIVE"
    st = ls.linestyle
    k = 2.0 ** -sc.view_settings.exposure          # lines are composited before the view transform: undo the exposure lift
    st.color = tuple(c * k for c in color); st.alpha = 0.9
    st.thickness = width * r.resolution_percentage / 100.0
    st.thickness_position = "CENTER"
    st.caps = "ROUND"
    t = st.thickness_modifiers.new("taper", "ALONG_STROKE")
    t.mapping = "CURVE"; t.influence = 0.6
    n = st.geometry_modifiers.new("wobble", "PERLIN_NOISE_1D")
    n.frequency = 6.0; n.amplitude = 0.6 * r.resolution_percentage / 100.0; n.seed = 7


def grade(temp=6500.0, tint=0.0, sat=1.0, lift=0.0):
    """The era's grade: white point (K; above 6500 warms the picture, below cools it), saturation in the compositor
    after the bloom, and an exposure lift in stops."""
    sc = bpy.context.scene; vs = sc.view_settings
    if temp != 6500.0 or tint:
        vs.use_white_balance = True; vs.white_balance_temperature = temp; vs.white_balance_tint = tint
    vs.exposure += lift
    if sat != 1.0:
        t = sc.compositing_node_group
        out = next(n for n in t.nodes if n.type == "GROUP_OUTPUT")
        src = out.inputs[0].links[0].from_socket
        h = t.nodes.new("CompositorNodeHueSat")
        for k, v in (("Hue", 0.5), ("Saturation", sat), ("Value", 1.0), ("Fac", 1.0)):
            try: h.inputs[k].default_value = v
            except Exception as e: print("huesat", k, e)
        t.links.new(src, h.inputs["Image"]); t.links.new(h.outputs["Image"], out.inputs[0])


# the eras by colour (one sepia grade for every era hid the time jumps): warm childhood, grey grief,
# plain daylight school years, blue quake night, clean present, and the warm 7:10 again when the wish comes true
ERA = {"memory": (7400, 0, 1.08, 0.0), "grief": (5800, 0, 1.0, 0.0), "school": (7800, 0, 1.0, 0.25), "quake": (5800, 0, 1.0, 0.6),
       "now": (6100, 0, 1.0, 0.35), "home": (7400, 0, 1.08, 0.2), "dawn": (6800, 0, 1.0, 0.2)}
SHOT_ERA = {**{s: "memory" for s in ("01", "02", "03", "04", "05", "06", "07", "08", "09", "10a", "10b", "10c")},
            **{s: "grief" for s in ("11", "12n", "12m", "12p", "13", "14")},
            **{s: "school" for s in ("15a", "15b", "15c", "15d", "15f", "15h")},
            **{s: "quake" for s in ("17", "18", "19", "20", "22")},
            **{s: "now" for s in ("23a", "23b", "23c", "24c")},
            **{s: "home" for s in ("24", "25", "26", "27", "28", "29a", "29b")}, "30": "dawn", "32": "dawn"}


def era_grade(sid, override=""):
    """grade a shot by its era (override: "temp,tint,sat,lift", or "0" for none)."""
    if override == "0": return
    g = [float(x) for x in override.split(",")] if override else ERA.get(SHOT_ERA.get(sid, ""), None)
    if g: grade(*g)
