"""kage.py: the family of "7:10" as jointed cut-paper shadow puppets (kage-e). Each puppet is a tree of flat card parts in
its own x-z plane (x forward, z up, metres), pinned at joints. Poses are joint angles in degrees (positive = the part
swings forward/up, counter-clockwise seen with x to the right). The same data draws a pose sheet with PIL
(tools/kage_sheet.py) and builds the puppets in Blender (build())."""
import math

def chaikin(pts, it=3, closed=True):
    P = list(pts)
    for _ in range(it):
        Q = []
        n = len(P)
        for i in range(n if closed else n - 1):
            a, b = P[i], P[(i + 1) % n]
            Q.append((0.75 * a[0] + 0.25 * b[0], 0.75 * a[1] + 0.25 * b[1]))
            Q.append((0.25 * a[0] + 0.75 * b[0], 0.25 * a[1] + 0.75 * b[1]))
        P = Q
    return P

def capsule(p0, p1, r0, r1, n=10):
    """a limb: round-ended taper from p0 (radius r0) to p1 (radius r1), as an outline."""
    dx, dz = p1[0] - p0[0], p1[1] - p0[1]; L = math.hypot(dx, dz); ux, uz = dx / L, dz / L; nx, nz = -uz, ux
    out = []
    for k in range(n + 1):                      # cap at p1
        a = -math.pi / 2 + math.pi * k / n
        out.append((p1[0] + r1 * (ux * math.cos(a) + nx * math.sin(a)), p1[1] + r1 * (uz * math.cos(a) + nz * math.sin(a))))
    for k in range(n + 1):                      # cap at p0
        a = math.pi / 2 + math.pi * k / n
        out.append((p0[0] + r0 * (ux * math.cos(a) + nx * math.sin(a)), p0[1] + r0 * (uz * math.cos(a) + nz * math.sin(a))))
    return out

HOLE = 99      # layer of a part that is a hole cut in its parent card (the lamp shines through it)

def eyes(c, hw, hh, px, w, L):
    """a cut eye in the head card, and a lid card that drops over it: pose "lid" 0 = open (the lid stands up inside the
    head's own shadow), -90 = shut (it lies over the hole). c: eye centre; hw, hh: half width, half height; px: the lid's
    pin (on the eye's line, behind it); w: half width of the lid; L: its length."""
    e = [(c[0] + hw * math.cos(2 * math.pi * k / 14), c[1] + hh * math.sin(2 * math.pi * k / 14) * (1.0 if k <= 7 else 0.7)) for k in range(14)]
    lid = [(px - w, c[1] - 0.003), (px + w, c[1] - 0.003), (px + w, c[1] + L), (px - w, c[1] + L)]
    return [("lid", "head", (px, c[1]), lid, 0, 0), ("eye", "head", c, e, 0, HOLE)]

def S(pts, s, dx=0.0, dz=0.0):
    return [(x * s + dx, z * s + dz) for x, z in pts]

# ---------------------------------------------------------------- the people
# part: (name, parent, pivot(x,z), outline [(x,z)], smooth_iterations, layer)   layer < 0 = far side (behind)
def adult_man(h=1.75, case=True, glasses=False, case_hand="N"):
    s = h / 1.75
    head = [(-0.05, 1.47), (-0.06, 1.53), (-0.095, 1.58), (-0.105, 1.64), (-0.088, 1.71), (-0.045, 1.752), (0.01, 1.765), (0.06, 1.757),
            (0.098, 1.737), (0.081, 1.722), (0.09, 1.69), (0.093, 1.665), (0.087, 1.652), (0.10, 1.635), (0.113, 1.616), (0.097, 1.607),
            (0.099, 1.597), (0.092, 1.590), (0.097, 1.583), (0.089, 1.572), (0.095, 1.556), (0.08, 1.543), (0.04, 1.538), (0.035, 1.50), (0.035, 1.47)]
    torso = [(-0.06, 1.505), (-0.10, 1.49), (-0.135, 1.46), (-0.145, 1.40), (-0.14, 1.25), (-0.125, 1.08), (-0.135, 0.84), (-0.12, 0.80),
             (0.11, 0.80), (0.125, 0.84), (0.12, 1.00), (0.135, 1.20), (0.142, 1.30), (0.128, 1.40), (0.07, 1.475), (0.045, 1.50)]
    shoe = [(-0.055, 0.10), (-0.065, 0.02), (-0.06, 0.0), (0.17, 0.0), (0.215, 0.012), (0.21, 0.035), (0.17, 0.06), (0.05, 0.10)]
    hand = [(-0.032, 0.875), (-0.038, 0.80), (-0.02, 0.765), (0.012, 0.76), (0.035, 0.785), (0.04, 0.825), (0.056, 0.832), (0.064, 0.848), (0.05, 0.858), (0.03, 0.875)]   # with a thumb
    P = [("torso", None, (0.0, 0.95), torso, 2, 0),
         ("head", "torso", (0.0, 1.49), head, 1, 0),
         ("thighF", "torso", (0.0, 0.93), capsule((0.0, 0.93), (0.0, 0.50), 0.085, 0.062), 1, -1),
         ("shinF", "thighF", (0.0, 0.50), capsule((0.0, 0.50), (0.0, 0.085), 0.06, 0.045) , 1, -1),
         ("footF", "shinF", (0.0, 0.07), shoe, 1, -1),
         ("thighN", "torso", (0.0, 0.93), capsule((0.0, 0.93), (0.0, 0.50), 0.085, 0.062), 1, 1),
         ("shinN", "thighN", (0.0, 0.50), capsule((0.0, 0.50), (0.0, 0.085), 0.06, 0.045), 1, 1),
         ("footN", "shinN", (0.0, 0.07), shoe, 1, 1),
         ("uarmF", "torso", (0.0, 1.41), capsule((0.0, 1.41), (0.0, 1.12), 0.058, 0.046), 1, -2),
         ("farmF", "uarmF", (0.0, 1.12), capsule((0.0, 1.12), (0.0, 0.86), 0.044, 0.036) + [], 1, -2),
         ("handF", "farmF", (0.0, 0.86), hand, 1, -2),
         ("uarmN", "torso", (0.0, 1.41), capsule((0.0, 1.41), (0.0, 1.12), 0.058, 0.046), 1, 2),
         ("farmN", "uarmN", (0.0, 1.12), capsule((0.0, 1.12), (0.0, 0.86), 0.044, 0.036), 1, 2),
         ("handN", "farmN", (0.0, 0.86), hand, 1, 2)]
    if glasses:   # round lenses: a big round hole with a slit for the arm back to the ear
        P += eyes((0.055, 1.650), 0.021, 0.021, 0.030, 0.025, 0.055)
        P.append(("arm", "head", (0.0, 1.656), [(-0.045, 1.653), (0.028, 1.653), (0.028, 1.659), (-0.045, 1.659)], 0, HOLE))
    if case:
        ch = "hand" + case_hand; cl = 3 if case_hand == "N" else -3
        P.append(("case", ch, (0.0, 0.79), [(-0.20, 0.76), (0.20, 0.76), (0.205, 0.50), (-0.205, 0.50)] , 0, cl))
        P.append(("case_h", ch, (0.0, 0.79), [(-0.05, 0.76), (-0.045, 0.80), (0.045, 0.80), (0.05, 0.76), (0.035, 0.76), (0.03, 0.787), (-0.03, 0.787), (-0.035, 0.76)], 0, cl))
    return [(n, p, (pv[0] * s, pv[1] * s), S(o, s), it, ly) for n, p, pv, o, it, ly in P]

def child(h=1.05, hat=True, bag=False):
    """a small child: big head, short body. Built at 1.05 m and scaled."""
    s = h / 1.05
    head = [(-0.04, 0.80), (-0.075, 0.86), (-0.095, 0.93), (-0.088, 1.0), (-0.055, 1.04), (0.0, 1.05), (0.05, 1.035),
            (0.078, 1.0), (0.085, 0.965), (0.082, 0.952), (0.098, 0.935), (0.085, 0.925), (0.088, 0.905), (0.078, 0.885),
            (0.05, 0.868), (0.03, 0.86), (0.03, 0.80)]
    if hat:   # the round kindergarten hat with its brim
        head = [(-0.04, 0.80), (-0.075, 0.86), (-0.092, 0.92), (-0.118, 0.955), (-0.105, 0.97), (-0.088, 1.02), (-0.05, 1.065), (0.01, 1.075),
                (0.06, 1.05), (0.085, 1.0), (0.125, 0.975), (0.122, 0.962), (0.085, 0.962), (0.082, 0.952), (0.098, 0.935), (0.085, 0.925),
                (0.088, 0.905), (0.078, 0.885), (0.05, 0.868), (0.03, 0.86), (0.03, 0.80)]
    torso = [(-0.04, 0.82), (-0.085, 0.79), (-0.10, 0.70), (-0.095, 0.55), (-0.10, 0.44), (0.10, 0.44), (0.105, 0.55), (0.10, 0.70), (0.08, 0.79), (0.04, 0.82)]
    leg = lambda: capsule((0.0, 0.48), (0.0, 0.26), 0.058, 0.04)
    shin = lambda: capsule((0.0, 0.26), (0.0, 0.06), 0.036, 0.032)
    foot = [(-0.04, 0.085), (-0.045, 0.0), (0.12, 0.0), (0.125, 0.025), (0.09, 0.06), (0.02, 0.085)]
    hand = [(-0.022, 0.49), (-0.025, 0.44), (0.0, 0.425), (0.022, 0.44), (0.02, 0.49)]
    P = [("torso", None, (0.0, 0.50), torso, 2, 0),
         ("head", "torso", (0.0, 0.81), head, 1, 0),
         ("thighF", "torso", (0.0, 0.48), leg(), 1, -1), ("shinF", "thighF", (0.0, 0.26), shin(), 1, -1), ("footF", "shinF", (0.0, 0.05), foot, 1, -1),
         ("thighN", "torso", (0.0, 0.48), leg(), 1, 1), ("shinN", "thighN", (0.0, 0.26), shin(), 1, 1), ("footN", "shinN", (0.0, 0.05), foot, 1, 1),
         ("uarmF", "torso", (0.0, 0.77), capsule((0.0, 0.77), (0.0, 0.62), 0.036, 0.03), 1, -2),
         ("farmF", "uarmF", (0.0, 0.62), capsule((0.0, 0.62), (0.0, 0.49), 0.03, 0.026), 1, -2),
         ("handF", "farmF", (0.0, 0.49), hand, 1, -2),
         ("uarmN", "torso", (0.0, 0.77), capsule((0.0, 0.77), (0.0, 0.62), 0.036, 0.03), 1, 2),
         ("farmN", "uarmN", (0.0, 0.62), capsule((0.0, 0.62), (0.0, 0.49), 0.03, 0.026), 1, 2),
         ("handN", "farmN", (0.0, 0.49), hand, 1, 2)]
    if bag:   # a randoseru on his back
        P.append(("bag", "torso", (0.0, 0.70), [(-0.09, 0.78), (-0.25, 0.775), (-0.27, 0.74), (-0.265, 0.53), (-0.245, 0.50), (-0.09, 0.51)], 1, 3))
    return [(n, p, (pv[0] * s, pv[1] * s), S(o, s), it, ly) for n, p, pv, o, it, ly in P]

def woman(h=1.60):
    s = h / 1.60
    head = [(-0.05, 1.33), (-0.07, 1.40), (-0.092, 1.45), (-0.13, 1.47), (-0.145, 1.51), (-0.125, 1.545), (-0.09, 1.55), (-0.07, 1.585),
            (-0.03, 1.60), (0.02, 1.598), (0.058, 1.575), (0.075, 1.54), (0.078, 1.52), (0.074, 1.51), (0.098, 1.485), (0.08, 1.472),
            (0.085, 1.46), (0.078, 1.45), (0.082, 1.44), (0.072, 1.422), (0.05, 1.412), (0.03, 1.40), (0.035, 1.33)]
    torso = [(-0.05, 1.36), (-0.11, 1.32), (-0.12, 1.20), (-0.095, 1.02), (-0.13, 0.86), (-0.17, 0.48), (0.17, 0.48), (0.13, 0.86),
             (0.10, 1.00), (0.12, 1.12), (0.12, 1.24), (0.095, 1.31), (0.04, 1.36)]
    P = [("torso", None, (0.0, 0.90), torso, 2, 0),
         ("head", "torso", (0.0, 1.35), head, 1, 0),
         ("thighF", "torso", (0.0, 0.62), capsule((0.0, 0.62), (0.0, 0.46), 0.05, 0.045), 1, -1),
         ("shinF", "thighF", (0.0, 0.46), capsule((0.0, 0.46), (0.0, 0.08), 0.045, 0.032), 1, -1),
         ("footF", "shinF", (0.0, 0.07), [(-0.04, 0.10), (-0.045, 0.0), (0.16, 0.0), (0.16, 0.025), (0.11, 0.06), (0.03, 0.10)], 1, -1),
         ("thighN", "torso", (0.0, 0.62), capsule((0.0, 0.62), (0.0, 0.46), 0.05, 0.045), 1, 1),
         ("shinN", "thighN", (0.0, 0.46), capsule((0.0, 0.46), (0.0, 0.08), 0.045, 0.032), 1, 1),
         ("footN", "shinN", (0.0, 0.07), [(-0.04, 0.10), (-0.045, 0.0), (0.16, 0.0), (0.16, 0.025), (0.11, 0.06), (0.03, 0.10)], 1, 1),
         ("uarmF", "torso", (0.0, 1.29), capsule((0.0, 1.29), (0.0, 1.03), 0.045, 0.036), 1, -2),
         ("farmF", "uarmF", (0.0, 1.03), capsule((0.0, 1.03), (0.0, 0.80), 0.035, 0.028), 1, -2),
         ("handF", "farmF", (0.0, 0.80), [(-0.025, 0.81), (-0.03, 0.75), (-0.005, 0.72), (0.025, 0.735), (0.03, 0.78), (0.022, 0.81)], 1, -2),
         ("uarmN", "torso", (0.0, 1.29), capsule((0.0, 1.29), (0.0, 1.03), 0.045, 0.036), 1, 2),
         ("farmN", "uarmN", (0.0, 1.03), capsule((0.0, 1.03), (0.0, 0.80), 0.035, 0.028), 1, 2),
         ("handN", "farmN", (0.0, 0.80), [(-0.025, 0.81), (-0.03, 0.75), (-0.005, 0.72), (0.025, 0.735), (0.03, 0.78), (0.022, 0.81)], 1, 2)]
    return [(n, p, (pv[0] * s, pv[1] * s), S(o, s), it, ly) for n, p, pv, o, it, ly in P]

# ---------------------------------------------------------------- posing (2D forward kinematics, shared with Blender)
def solve(parts, pose, root=(0.0, 0.0, 0.0)):
    """pose: {part: deg}; root: (x, z, deg) of the torso about its pivot. Returns {part: [(x,z)]} world outlines and
    {part: (pivot_world, angle)}."""
    byname = {p[0]: p for p in parts}
    T = {}
    def xf(name):
        if name in T: return T[name]
        n, par, pv, o, it, ly = byname[name]
        a = math.radians(pose.get(n, 0.0))
        if par is None:
            a += math.radians(root[2]); px, pz = pv[0] + root[0], pv[1] + root[1]
        else:
            ppv, pa, _ = xf(par)
            ppivot = byname[par][2]
            rx, rz = pv[0] - ppivot[0], pv[1] - ppivot[1]
            px = ppv[0] + rx * math.cos(pa) - rz * math.sin(pa); pz = ppv[1] + rx * math.sin(pa) + rz * math.cos(pa)
            a += pa
        T[name] = ((px, pz), a, pv); return T[name]
    out = {}
    for n, par, pv, o, it, ly in parts:
        (px, pz), a, pv0 = xf(n)
        pts = chaikin(o, it) if it else o
        out[n] = [(px + (x - pv0[0]) * math.cos(a) - (z - pv0[1]) * math.sin(a), pz + (x - pv0[0]) * math.sin(a) + (z - pv0[1]) * math.cos(a)) for x, z in pts]
    return out, T


# ---------------------------------------------------------------- acting curves
def ease(u, kind="inout"):
    u = min(1.0, max(0.0, u))
    if kind == "lin": return u
    if kind == "in": return u * u * u
    if kind == "out": return 1 - (1 - u) ** 3
    if kind == "back":           # overshoot and settle (follow-through)
        c = 1.9; return 1 + (c + 1) * (u - 1) ** 3 + c * (u - 1) ** 2
    if kind == "antic":          # pull back first (anticipation), then go
        c = 1.6; return (c + 1) * u ** 3 - c * u ** 2
    return u * u * (3 - 2 * u)

def sample(keys, f):
    """keys: [(frame, pose{}, root(x,z,deg), ease)] -> (pose, root) at frame f; the ease of a key shapes the move INTO it."""
    if f <= keys[0][0]: return dict(keys[0][1]), keys[0][2]
    for (f0, p0, r0, _), (f1, p1, r1, e1) in zip(keys, keys[1:]):
        if f0 <= f <= f1:
            u = ease((f - f0) / max(1e-9, f1 - f0), e1)
            names = set(p0) | set(p1)
            pose = {n: p0.get(n, 0.0) + (p1.get(n, 0.0) - p0.get(n, 0.0)) * u for n in names}
            root = tuple(a + (b - a) * u for a, b in zip(r0, r1))
            return pose, root
    return dict(keys[-1][1]), keys[-1][2]

# ---------------------------------------------------------------- Blender
def build(parts, name, origin, face=1, scale=1.0, card=None, gap=0.004, fade=None):
    """the puppet as flat black card parts in the world x-z plane at y = origin[1]; face=+1 looks toward +x, -1 toward -x.
    Returns rig {"root": empty, "parts": {name: obj}, "def": parts}."""
    import bpy
    if card is None:
        card = bpy.data.materials.get("kage_card")
        if card is None:
            card = bpy.data.materials.new("kage_card"); card.use_nodes = True
            bs = next(n for n in card.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
            bs.inputs["Base Color"].default_value = (0.012, 0.010, 0.009, 1); bs.inputs["Roughness"].default_value = 0.9
    if fade:      # a per-puppet card whose opacity is keyed: the shadow fades in and out (an in-camera dissolve)
        m = bpy.data.materials.new("kage_card_" + name); m.use_nodes = True; nt = m.node_tree; nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial"); mx = nt.nodes.new("ShaderNodeMixShader")
        tr = nt.nodes.new("ShaderNodeBsdfTransparent"); df = nt.nodes.new("ShaderNodeBsdfDiffuse")
        df.inputs["Color"].default_value = (0.012, 0.010, 0.009, 1)
        nt.links.new(tr.outputs[0], mx.inputs[1]); nt.links.new(df.outputs[0], mx.inputs[2]); nt.links.new(mx.outputs[0], out.inputs["Surface"])
        for f, v in fade:
            mx.inputs[0].default_value = v; mx.inputs[0].keyframe_insert("default_value", frame=f)
        card = m
    root = bpy.data.objects.new(name, None); bpy.context.scene.collection.objects.link(root)
    root.location = origin; root.scale = (scale * face, scale, scale)
    from mathutils import Vector, geometry
    byname = {p[0]: p for p in parts}; objs = {}
    holes = {}
    for n, par, pv, o, it, ly in parts:
        if ly == HOLE: holes.setdefault(par, []).append(chaikin(o, it) if it else o)
    for n, par, pv, o, it, ly in parts:
        if ly == HOLE: continue
        pts = chaikin(o, it) if it else o
        me = bpy.data.meshes.new("kg_%s_%s" % (name, n))
        if n in holes:     # the card with its cut-outs, filled as triangles around the holes
            loops = [[Vector((x - pv[0], 0.0, z - pv[1])) for x, z in lp] for lp in [pts] + holes[n]]
            me.from_pydata([v for lp in loops for v in lp], [], [tuple(t) for t in geometry.tessellate_polygon(loops)])
        else:
            me.from_pydata([(x - pv[0], 0.0, z - pv[1]) for x, z in pts], [], [list(range(len(pts)))])
        ob = bpy.data.objects.new(me.name, me); bpy.context.scene.collection.objects.link(ob)
        me.materials.append(card)
        if par is None:
            ob.parent = root; ob.location = (pv[0], -ly * gap, pv[1])
        else:
            ob.parent = objs[par]; ppv = byname[par][2]; ply = byname[par][5]
            ob.location = (pv[0] - ppv[0], -(ly - ply) * gap, pv[1] - ppv[1])
        ob.visible_camera = False; ob.visible_glossy = False
        objs[n] = ob
    return {"root": root, "parts": objs, "def": parts, "face": face}

def key(rig, f, pose, root=(0.0, 0.0, 0.0)):
    import math as m
    for n, par, pv, o, it, ly in rig["def"]:
        if n not in rig["parts"]: continue
        ob = rig["parts"][n]
        a = pose.get(n, 0.0) + (root[2] if par is None else 0.0)
        ob.rotation_euler = (0.0, -m.radians(a), 0.0); ob.keyframe_insert("rotation_euler", frame=f)
        if par is None:
            ob.location = (pv[0] + root[0], ob.location.y, pv[1] + root[1]); ob.keyframe_insert("location", frame=f)

def perform(rig, keys, f0, f1, step=2, blink=True, shut=()):
    """bake the keyposes on twos (step) with held frames between: the stop-motion cadence. A puppet with a lid blinks
    now and then by itself (two frames on twos), unless its eyes are already shut."""
    import bpy, random
    pe = bpy.context.preferences.edit; old = pe.keyframe_new_interpolation_type; pe.keyframe_new_interpolation_type = "CONSTANT"
    rnd = random.Random(sum(map(ord, rig["root"].name)))
    lid = blink and "lid" in rig["parts"]; nb = f0 + rnd.randint(16, 60)
    f = f0
    while f <= f1:
        pose, root = sample(keys, f)
        if lid and any(a <= f < b for a, b in shut): pose = dict(pose, lid=-90.0)          # eyes shut (asleep, crying, praying)
        if lid and nb <= f < nb + 4 and pose.get("lid", 0.0) > -45.0: pose = dict(pose, lid=-90.0)
        if lid and f >= nb + 4: nb += rnd.randint(56, 110)
        key(rig, f, pose, root); f += step
    pe.keyframe_new_interpolation_type = old


def son(h=1.80, case=False):
    """the boy grown up: taller than his father was, fuller hair with a fringe, round glasses."""
    P = adult_man(1.75, case=case, glasses=True)
    hair = [(-0.05, 1.47), (-0.06, 1.53), (-0.095, 1.58), (-0.11, 1.64), (-0.10, 1.72), (-0.06, 1.775), (0.0, 1.79), (0.06, 1.78),
            (0.10, 1.75), (0.114, 1.722), (0.09, 1.712), (0.09, 1.69), (0.093, 1.665), (0.087, 1.652), (0.10, 1.635), (0.113, 1.616),
            (0.097, 1.607), (0.099, 1.597), (0.092, 1.590), (0.097, 1.583), (0.089, 1.572), (0.095, 1.556), (0.08, 1.543), (0.04, 1.538),
            (0.035, 1.50), (0.035, 1.47)]
    out = [(n, p, pv, hair if n == "head" else o, it, ly) for n, p, pv, o, it, ly in P]
    s = h / 1.75
    return [(n, p, (pv[0] * s, pv[1] * s), S(o, s), it, ly) for n, p, pv, o, it, ly in out]

def teen(h=1.62):
    """a high-school boy in a gakuran (stand collar, cap with a peak): the adult build, slimmer, scaled."""
    P = adult_man(1.75, case=False)
    cap_head = [(-0.05, 1.47), (-0.06, 1.53), (-0.095, 1.58), (-0.103, 1.65), (-0.098, 1.70), (-0.06, 1.765), (0.0, 1.78), (0.06, 1.77),
                (0.085, 1.735), (0.16, 1.715), (0.155, 1.703), (0.088, 1.705), (0.09, 1.69), (0.093, 1.665), (0.087, 1.652), (0.10, 1.635),
                (0.113, 1.616), (0.097, 1.607), (0.099, 1.597), (0.092, 1.590), (0.097, 1.583), (0.089, 1.572), (0.095, 1.556), (0.08, 1.543),
                (0.04, 1.538), (0.035, 1.50), (0.035, 1.47)]
    gaku = [(-0.06, 1.53), (-0.09, 1.49), (-0.13, 1.46), (-0.138, 1.40), (-0.13, 1.25), (-0.118, 1.08), (-0.12, 0.88), (0.11, 0.88),
            (0.115, 1.00), (0.125, 1.20), (0.13, 1.32), (0.115, 1.42), (0.06, 1.48), (0.05, 1.53)]
    out = []
    for n, p, pv, o, it, ly in P:
        if n == "head": o = cap_head
        if n == "torso": o = gaku
        out.append((n, p, pv, o, it, ly))
    s = h / 1.75
    return [(n, p, (pv[0] * s, pv[1] * s), S(o, s), it, ly) for n, p, pv, o, it, ly in out]

def toddler(h=0.85):
    """a small girl, two pigtails."""
    P = child(1.05, hat=False)
    head = [(-0.04, 0.80), (-0.075, 0.86), (-0.09, 0.90), (-0.13, 0.93), (-0.15, 0.965), (-0.13, 0.975), (-0.095, 0.96), (-0.088, 1.0),
            (-0.055, 1.04), (0.0, 1.05), (0.05, 1.035), (0.078, 1.0), (0.085, 0.965), (0.082, 0.952), (0.096, 0.935), (0.085, 0.925),
            (0.088, 0.905), (0.078, 0.885), (0.05, 0.868), (0.03, 0.86), (0.03, 0.80)]
    dress = [(-0.04, 0.82), (-0.085, 0.79), (-0.10, 0.70), (-0.13, 0.46), (0.13, 0.46), (0.10, 0.70), (0.08, 0.79), (0.04, 0.82)]
    out = []
    for n, p, pv, o, it, ly in P:
        if n == "head": o = head
        if n == "torso": o = dress
        out.append((n, p, pv, o, it, ly))
    s = h / 1.05
    return [(n, p, (pv[0] * s, pv[1] * s), S(o, s), it, ly) for n, p, pv, o, it, ly in out]

def thing(kind):
    """props as one-part puppets: (outline, pivot)."""
    if kind == "butsudan":       # a small family altar on a low chest, doors open, a bell bowl and an incense thread
        return [(-0.22, 0.0), (-0.22, 0.42), (-0.20, 0.42), (-0.20, 0.95), (-0.24, 0.97), (-0.24, 1.0), (0.24, 1.0), (0.24, 0.97), (0.20, 0.95),
                (0.20, 0.42), (0.22, 0.42), (0.22, 0.0)], (0.0, 0.0)
    if kind == "table":          # a low chabudai
        return [(-0.40, 0.0), (-0.38, 0.0), (-0.36, 0.28), (0.36, 0.28), (0.38, 0.0), (0.40, 0.0), (0.40, 0.30), (-0.40, 0.30)], (0.0, 0.0)
    if kind == "daruma":         # the daruma held in hands, profile
        return chaikin([(-0.06, 0.0), (-0.085, 0.04), (-0.09, 0.10), (-0.07, 0.15), (0.0, 0.17), (0.07, 0.15), (0.09, 0.10), (0.085, 0.04), (0.06, 0.0)], 2), (0.0, 0.0)
    if kind == "brush":
        return [(-0.004, 0.0), (0.004, 0.0), (0.004, 0.20), (0.008, 0.22), (0.0, 0.27), (-0.008, 0.22), (-0.004, 0.20)], (0.0, 0.0)
    raise KeyError(kind)


# ---------------------------------------------------------------- gaits and contacts
def gait(f0, f1, x0, x1, kind="walk", base=None, step=2, h=1.0):
    """keys for a walk or a run from local root x0 to x1 (the puppet's own units, along its facing) between frames f0..f1:
    legs and arms swing, the body bobs, on twos. base: pose dict merged under the swing."""
    base = dict(base or {})
    sw = {"walk": dict(th=24, sh=-38, ar=22, fa=18, bob=0.012, lean=-3, cyc=1.05),
          "run": dict(th=42, sh=-75, ar=55, fa=70, bob=0.035, lean=-12, cyc=0.62),
          "toddle": dict(th=28, sh=-30, ar=35, fa=20, bob=0.02, lean=-6, cyc=0.40)}[kind]
    keys = []; n = max(1, int(round((f1 - f0) / step)))
    for k in range(n + 1):
        f = f0 + k * step; u = k / n; t = (f - f0) / 24.0
        ph = 2 * math.pi * t / sw["cyc"]
        sL, sR = math.sin(ph), math.sin(ph + math.pi)
        p = dict(base)
        p["thighN"] = p.get("thighN", 0) + sw["th"] * sL; p["thighF"] = p.get("thighF", 0) + sw["th"] * sR
        p["shinN"] = p.get("shinN", 0) + sw["sh"] * max(0.0, -math.cos(ph)) ; p["shinF"] = p.get("shinF", 0) + sw["sh"] * max(0.0, math.cos(ph))
        p["uarmN"] = p.get("uarmN", 0) - sw["ar"] * sL; p["uarmF"] = p.get("uarmF", 0) - sw["ar"] * sR
        p["farmN"] = p.get("farmN", 0) + sw["fa"] * (0.5 + 0.5 * -sL); p["farmF"] = p.get("farmF", 0) + sw["fa"] * (0.5 + 0.5 * -sR)
        bob = sw["bob"] * h * abs(math.cos(ph))
        keys.append((f, p, (x0 + (x1 - x0) * u, bob - sw["bob"] * h, sw["lean"]), "lin"))
    return keys

def part_point(parts, pose, root, part, pt):
    """where a point given in rest coordinates on a part goes, in the puppet's local plane (units of its build)."""
    _, T = solve(parts, pose, root)
    (px, pz), a, pv = T[part]
    x, z = pt[0] - pv[0], pt[1] - pv[1]
    return (px + x * math.cos(a) - z * math.sin(a), pz + x * math.sin(a) + z * math.cos(a))

def to_world(rig, xz):
    o = rig["root"].location; s = rig["root"].scale
    return (o.x + xz[0] * s.x, o.z + xz[1] * s.z)

def from_world(rig, wxz):
    o = rig["root"].location; s = rig["root"].scale
    return ((wxz[0] - o.x) / s.x, (wxz[1] - o.z) / s.z)

def root_for(parts, pose, deg, part, pt, target):
    """the root offset (x, z, deg) that puts pt (rest coords on part) at target (local plane coords), with the
    puppet rotated by deg and posed by pose."""
    q = part_point(parts, pose, (0.0, 0.0, deg), part, pt)
    return (target[0] - q[0], target[1] - q[1], deg)
