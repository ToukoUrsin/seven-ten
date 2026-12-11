"""k3d: Blender helpers on top of k3d_base (re-exported here): cameras, lights, labels."""
import os, sys, json, math, pathlib
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from k3d_base import *          # noqa: F401,F403
import k3d_base as _b

try:
    import bpy
    from mathutils import Matrix, Vector, Quaternion
except ImportError:
    bpy = None


# ============================================================================ studio
def studio(frames=(1, 96), exposure=0.0, look="punchy", bloom=0.18, motion_blur=True, rig=False, res=(1920, 1080)):
    """The base look: new_scene (black world, AgX + look, OIDN, adaptive, persistent data, 180 deg shutter, bloom)
    tuned for CPU. No default rig (rig=True adds a three-point rig); light each shot with key_light()/rim_light()."""
    s = new_scene(res=res, exposure=exposure, look=look, bloom=bloom, rig=rig, motion_blur=motion_blur, frames=frames)
    for prop, val in (("compositor_device", "CPU"), ("compositor_precision", "FULL")):
        try: setattr(s.render, prop, val)
        except Exception as e: log("no", prop, e)
    c = s.cycles
    c.adaptive_threshold = 0.02
    c.max_bounces = 6; c.diffuse_bounces = 2; c.glossy_bounces = 3; c.transmission_bounces = 6; c.volume_bounces = 0
    c.transparent_max_bounces = 12
    try: c.use_light_tree = True
    except Exception: pass
    return s


def key_light(pos, target, power=800.0, cone=30.0, soft=0.6, radius=0.1, color=(1.0, 0.92, 0.82), name="key"):
    """A warm flagged spot (the one key light with intent). Power in W; cone in degrees."""
    return light(name, pos, target, power, "SPOT", cone=cone, blend=soft, radius=radius, color=color)


def rim_light(pos, target, power=300.0, size=(0.2, 2.0), color=(0.70, 0.84, 1.0), spread=100, name="rim"):
    return light(name, pos, target, power, "AREA", size=size, color=color, spread=spread)


def sun(direction=(-0.5, 0.6, -0.35), strength=3.0, angle=1.5, color=(1.0, 0.9, 0.78), name="sun"):
    """A low warm sun for landscape shots (direction = where the light travels)."""
    L = bpy.data.lights.new(name, "SUN"); L.energy = strength; L.angle = math.radians(angle); L.color = color
    o = bpy.data.objects.new(name, L); bpy.context.scene.collection.objects.link(o)
    o.rotation_mode = "QUATERNION"; o.rotation_quaternion = Vector(direction).normalized().to_track_quat("-Z", "Y")
    return o


def sky_fill(strength=0.02, color=(0.55, 0.65, 0.85)):
    """A very dim cool world light so shadow sides are not dead black (landscapes); the camera still sees black."""
    w = bpy.context.scene.world; nt = _b._tree(w)
    bg = next(n for n in nt.nodes if n.type == "BACKGROUND")
    bg.inputs["Color"].default_value = (*color, 1); bg.inputs["Strength"].default_value = strength
    lp = nt.nodes.new("ShaderNodeLightPath"); mix = nt.nodes.new("ShaderNodeMixShader")
    blk = nt.nodes.new("ShaderNodeBackground"); blk.inputs["Color"].default_value = (0, 0, 0, 1)
    out = next(n for n in nt.nodes if n.type == "OUTPUT_WORLD")
    nt.links.new(lp.outputs["Is Camera Ray"], mix.inputs[0]); nt.links.new(bg.outputs[0], mix.inputs[1])
    nt.links.new(blk.outputs[0], mix.inputs[2]); nt.links.new(mix.outputs[0], out.inputs[0])


def fog(density=0.0004, color=(0.6, 0.65, 0.75)):
    """Thin atmosphere for big scale (depth cue). Costs render time: keep density low, wides only."""
    w = bpy.context.scene.world; nt = _b._tree(w)
    out = next(n for n in nt.nodes if n.type == "OUTPUT_WORLD")
    v = nt.nodes.new("ShaderNodeVolumePrincipled"); v.inputs["Density"].default_value = density
    v.inputs["Color"].default_value = (*color, 1)
    nt.links.new(v.outputs[0], out.inputs["Volume"])
    return v


# ============================================================================ cameras with scale jumps
def orbit_pos(target, dist, az, el):
    """Camera position for an orbit: az degrees (0 = camera south of the target looking north, 90 = camera east),
    el degrees above the horizon, dist metres."""
    t = np.asarray(target, float); a = math.radians(az); e = math.radians(el)
    return t + dist * np.array([math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e)])


def scale_move(cam, keys, easing="inout", drift=0.0, seed=1, clip_ratio=0.002, far_ratio=40.0):
    """A camera move that may span many orders of magnitude (0.3 m to 30 km) without lurching: distance is
    interpolated in log space, target, azimuth and elevation smoothly, one ease over the whole move; clip planes follow
    the distance every frame. keys: [{"frame", "target": xyz, "dist": m, "az": deg, "el": deg, "lens", "fstop",
    "roll"}], later keys inherit missing values. Returns the frames keyed."""
    K = []; last = {"lens": cam.data.lens, "fstop": cam.data.dof.aperture_fstop, "roll": 0.0, "az": 0.0, "el": 20.0}
    for k in keys:
        last = {**last, **k}; K.append(dict(last))
    f0, f1 = int(K[0]["frame"]), int(K[-1]["frame"]); frames = np.arange(f0, f1 + 1)
    kt = np.array([k["frame"] for k in K], float)
    tt = f0 + ease((frames - f0) / max(1, f1 - f0), easing) * (f1 - f0)
    def tr(vals):
        v = np.asarray(vals, float).reshape(len(K), -1)
        if len(K) > 2: return interp_cubic(kt, v, tt)
        return v[0] + (v[-1] - v[0]) * ((tt - f0) / max(1, f1 - f0))[:, None]
    tgt = tr([k["target"] for k in K]); ld = tr([math.log(k["dist"]) for k in K])[:, 0]
    az = np.radians(tr([k["az"] for k in K])[:, 0]); el = np.radians(tr([k["el"] for k in K])[:, 0])
    lens = tr([k["lens"] for k in K])[:, 0]; fst = tr([k["fstop"] for k in K])[:, 0]; roll = tr([k["roll"] for k in K])[:, 0]
    ld = np.clip(ld, min(math.log(k["dist"]) for k in K), max(math.log(k["dist"]) for k in K))
    d = np.exp(ld)
    pos = tgt + d[:, None] * np.stack([np.sin(az) * np.cos(el), -np.cos(az) * np.cos(el), np.sin(el)], 1)
    dp, dr = _b._drift(frames, drift, seed) if drift else (np.zeros((len(frames), 3)), np.zeros((len(frames), 3)))
    cam.data.dof.focus_object = None; prev = None
    for i, f in enumerate(frames):
        q = look_at_quat(pos[i], tgt[i], roll[i])
        if drift: q = q @ Quaternion((1, 0, 0), dr[i, 0]) @ Quaternion((0, 1, 0), dr[i, 1])
        if prev is not None and q.dot(prev) < 0: q.negate()
        prev = q.copy()
        cam.location = Vector(pos[i]) + (q @ Vector(dp[i] * d[i] * 4) if drift else Vector((0, 0, 0)))
        cam.rotation_quaternion = q
        cam.keyframe_insert("location", frame=int(f)); cam.keyframe_insert("rotation_quaternion", frame=int(f))
        cd = cam.data
        cd.lens = lens[i]; cd.keyframe_insert("lens", frame=int(f))
        cd.dof.aperture_fstop = fst[i]; cd.dof.keyframe_insert("aperture_fstop", frame=int(f))
        cd.dof.focus_distance = d[i]; cd.dof.keyframe_insert("focus_distance", frame=int(f))
        cd.clip_start = max(0.001, d[i] * clip_ratio); cd.keyframe_insert("clip_start", frame=int(f))
        cd.clip_end = d[i] * far_ratio + 1000.0; cd.keyframe_insert("clip_end", frame=int(f))
    return frames


# ============================================================================ type in 3D
def _font(weight="Bold"):
    p = {"Bold": "InterTT-Bold.ttf", "SemiBold": "InterTT-SemiBold.ttf", "Medium": "InterTT-Medium.ttf",
         "Mono": "IBMPlexMono-Medium.ttf", "MonoRegular": "IBMPlexMono-Regular.ttf"}.get(weight, weight)
    path = str(FONTS / p) if not os.path.isabs(p) else p
    for f in bpy.data.fonts:
        if f.filepath == path: return f
    return bpy.data.fonts.load(path)


def _glow_material(name="k3d_glow"):
    """Emission whose colour, strength and opacity come from object properties o["col"], o["strength"], o["fade"]."""
    if name in bpy.data.materials: return bpy.data.materials[name]
    m, nt = _b._nodes(name)
    out = _b._n(nt, "ShaderNodeOutputMaterial"); em = _b._n(nt, "ShaderNodeEmission"); tr = _b._n(nt, "ShaderNodeBsdfTransparent")
    mix = _b._n(nt, "ShaderNodeMixShader")
    a = lambda nm: _b._n(nt, "ShaderNodeAttribute", attribute_type="OBJECT", attribute_name=nm)
    nt.links.new(a("col").outputs["Color"], em.inputs["Color"]); nt.links.new(a("strength").outputs["Fac"], em.inputs["Strength"])
    nt.links.new(a("fade").outputs["Fac"], mix.inputs[0]); nt.links.new(tr.outputs[0], mix.inputs[1]); nt.links.new(em.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], out.inputs[0])
    return m


def text(string, size=0.05, weight="Bold", align="LEFT", color=MIND, strength=4.0, fade=1.0, extrude=0.0,
         location=(0, 0, 0), name="text", face=None, spacing=1.0):
    """3D text as a mesh, glowing warm white by default (the mind layer's type). size = cap height in metres (roughly).
    face = a camera object: the text turns to face it every frame. Fade with fade_key(o, frames, values)."""
    cu = bpy.data.curves.new(name, "FONT"); cu.body = string; cu.font = _font(weight); cu.size = size / 0.72
    cu.align_x = align; cu.align_y = "BOTTOM_BASELINE"; cu.extrude = extrude; cu.space_character = spacing
    o = bpy.data.objects.new(name + "_curve", cu); bpy.context.scene.collection.objects.link(o)
    dg = bpy.context.evaluated_depsgraph_get(); me = bpy.data.meshes.new_from_object(o.evaluated_get(dg))
    bpy.data.objects.remove(o)
    mo = bpy.data.objects.new(name, me); bpy.context.scene.collection.objects.link(mo); mo.location = location
    me.materials.append(_glow_material())
    c = hexc(color) if isinstance(color, str) else color
    mo["col"] = list(c[:3]); mo["strength"] = float(strength); mo["fade"] = float(fade)
    mo.visible_shadow = False; mo.visible_diffuse = False; mo.visible_glossy = False
    if face is not None:
        cns = mo.constraints.new("TRACK_TO"); cns.target = face; cns.track_axis = "TRACK_Z"; cns.up_axis = "UP_Y"
    return mo


def fade_key(obj, frames, values, prop="fade"):
    """Eased keys of a custom property (fade, strength, draw) between the given frames."""
    f0, f1 = int(frames[0]), int(frames[-1]); fr = np.arange(f0, f1 + 1); kf = np.asarray(frames, float); v = np.asarray(values, float)
    vals = np.zeros(len(fr))
    for i in range(len(kf) - 1):
        m = (fr >= kf[i]) & (fr <= kf[i + 1])
        vals[m] = v[i] + (v[i + 1] - v[i]) * ease((fr[m] - kf[i]) / max(1e-9, kf[i + 1] - kf[i]))
    key(obj, '["%s"]' % prop, fr, vals)


def scale_with_distance(obj, cam, px=40.0, frames=None, anchor=None):
    """Key obj's scale so it keeps about px pixels of height (for size=1 text: cap height) on a 1080 frame whatever the
    camera distance does: labels that stay readable through a scale jump."""
    s = bpy.context.scene; frames = list(frames or range(s.frame_start, s.frame_end + 1))
    for f in frames:
        s.frame_set(f)
        p = Vector(anchor) if anchor is not None else obj.matrix_world.translation
        fwd = cam.matrix_world.to_quaternion() @ Vector((0, 0, -1))
        d = max(1e-4, (p - cam.matrix_world.translation).dot(fwd))
        h = d * (cam.data.sensor_width * 1080 / 1920) / cam.data.lens
        sc = px / 1080 * h
        obj.scale = (sc, sc, sc); obj.keyframe_insert("scale", frame=f)


# ============================================================================ the findings layer
def findings(spec, to_world=None, cam=None):
    """Draw the product's real outputs into the scene from a JSON spec (path or dict):

    {"items": [{"id": "trail", "kind": "line" | "points" | "ring" | "label",
                "points": [[x, y, z], ...]  or  "latlon": [[lat, lon], ...]   (to_world(lat, lon) -> xyz),
                "text": "Lost Pond Trail", "value": "550 m", "text_at": [x, y, z], "text_px": 30,
                "width": 2.0, "draw": [f0, f1], "fade": [f0, f1], "dashed": [dash, gap], "radius": r,
                "color": "#F2EDE3", "strength": 6}]}

    Each item draws on over 'draw', stays, and fades over 'fade'. Labels face the camera and keep their pixel size
    when cam is given. Returns {id: [objects]}. Build the spec only from the product's real output."""
    if isinstance(spec, (str, pathlib.Path)): spec = json.loads(pathlib.Path(spec).read_text())
    made = {}
    for it in spec["items"]:
        objs = []
        pts = it.get("points")
        if pts is None and "latlon" in it and to_world: pts = [to_world(*ll) for ll in it["latlon"]]
        col = it.get("color", MIND); st = float(it.get("strength", 6.0)); w = float(it.get("width", 1.0))
        kind = it.get("kind", "line"); dr = it.get("draw", [1, 2])
        if kind == "ring" and pts:
            c = np.asarray(pts[0], float); r = float(it.get("radius", 10.0))
            pts = [tuple(c + [r * math.cos(a), r * math.sin(a), 0]) for a in np.linspace(0, 2 * math.pi, 96, endpoint=False)]
        if kind in ("line", "ring") and pts and len(pts) > 1:
            if cam is not None:
                o = px_line(pts, cam, px=float(it.get("px", 2.0)), closed=(kind == "ring" or it.get("closed", False)),
                            dashed=it.get("dashed"), color=col, strength=st, draw=0.0, name="f_" + it["id"])
            else:
                o = mind_line(pts, width=w, closed=(kind == "ring" or it.get("closed", False)), dashed=it.get("dashed"),
                              color=col, strength=st, draw=0.0, name="f_" + it["id"])
            mind_key(o, dr, draw=[0, 1]); objs.append(o)
        if kind == "points" and pts:
            o = (px_points(pts, cam, px=float(it.get("px", 6.0)), color=col, strength=st, draw=0.0, name="fp_" + it["id"])
                 if cam is not None else mind_points(pts, size=w, color=col, strength=st, draw=0.0, name="fp_" + it["id"]))
            mind_key(o, dr, draw=[0, 1]); objs.append(o)
        label = "  ".join(x for x in (it.get("text"), it.get("value")) if x)
        if label:
            at = it.get("text_at") or (pts[-1] if pts else (0, 0, 0))
            t = text(label, size=1.0, weight=it.get("weight", "SemiBold"), color=col, strength=st * 0.7, fade=0.0,
                     location=at, name="ft_" + it["id"], face=cam)
            if cam is not None: scale_with_distance(t, cam, px=float(it.get("text_px", 30)), anchor=at)
            fade_key(t, [dr[1] - 6, dr[1] + 6], [0, 1]); objs.append(t)
        if it.get("fade"):
            for o in objs: fade_key(o, it["fade"], [1, 0])
        made[it["id"]] = objs
    return made


# ============================================================================ product screens in the world
def image_material(path, name=None, strength=1.0, rough=0.08):
    """A screen: the image as emission behind a glossy glass coat (Fresnel) that catches the key light."""
    name = name or "screen_" + pathlib.Path(path).stem
    m, nt = _b._nodes(name)
    out = _b._n(nt, "ShaderNodeOutputMaterial"); img = _b._n(nt, "ShaderNodeTexImage")
    img.image = bpy.data.images.load(str(path), check_existing=True); img.interpolation = "Cubic"
    em = _b._n(nt, "ShaderNodeEmission"); em.inputs["Strength"].default_value = strength
    gl = _b._n(nt, "ShaderNodeBsdfGlossy"); gl.inputs["Roughness"].default_value = rough
    fr = _b._n(nt, "ShaderNodeFresnel"); fr.inputs["IOR"].default_value = 1.5
    mix = _b._n(nt, "ShaderNodeMixShader")
    nt.links.new(img.outputs["Color"], em.inputs["Color"])
    nt.links.new(fr.outputs[0], mix.inputs[0]); nt.links.new(em.outputs[0], mix.inputs[1]); nt.links.new(gl.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], out.inputs[0])
    return m, img.image


def phone(screen_png, height=0.147, location=(0, 0, 0), rotation=(0, 0, 0), strength=1.0, name="phone"):
    """A phone (rounded slab, black glass, dark metal band) with a real product screenshot on it, height metres tall
    (0.147 = 6.1 inch). Screen in local +Z. Returns the body; its screen object is a child."""
    im = bpy.data.images.load(str(screen_png), check_existing=True); asp = im.size[0] / max(1, im.size[1])
    H = height; sh = H - 0.007; sw = sh * asp; W = sw + 0.007; T = 0.0078
    bpy.ops.mesh.primitive_cube_add(size=1, location=(0, 0, 0)); body = bpy.context.active_object; body.name = name
    body.scale = (W, H, T); bpy.ops.object.transform_apply(scale=True)
    bv = body.modifiers.new("bevel", "BEVEL"); bv.width = 0.0035; bv.segments = 8; bv.limit_method = "NONE"
    body.data.materials.append(pbr(name + "_band", (0.06, 0.06, 0.07), metallic=1.0, rough=0.25, rough_var=0.03))
    bpy.ops.object.shade_smooth()
    bpy.ops.mesh.primitive_plane_add(size=1, location=(0, 0, T / 2 + 0.0003)); scr = bpy.context.active_object
    scr.name = name + "_screen"; scr.scale = (sw, sh, 1); bpy.ops.object.transform_apply(scale=True)
    m, _ = image_material(screen_png, strength=strength); scr.data.materials.append(m); scr.parent = body
    body.location = location; body.rotation_euler = rotation
    return body


def screen_plane(png, width=1.0, location=(0, 0, 0), rotation=(math.pi / 2, 0, 0), strength=1.0, name="screen"):
    """A bare screen (a monitor or a floating sheet) width metres wide at the image's aspect."""
    im = bpy.data.images.load(str(png), check_existing=True); asp = im.size[1] / max(1, im.size[0])
    bpy.ops.mesh.primitive_plane_add(size=1, location=location, rotation=rotation); o = bpy.context.active_object
    o.name = name; o.scale = (width, width * asp, 1); bpy.ops.object.transform_apply(scale=True)
    m, _ = image_material(png, strength=strength); o.data.materials.append(m)
    return o


# ============================================================================ lines and points of constant pixel width
def _px_group(kind, cam, mat, name):
    """Geometry Nodes group (one per object): a vertex chain (line) or loose vertices (points) turned into tubes /
    spheres whose thickness is k * distance to the camera, so a line keeps its pixel width through any scale jump.
    The camera and material are set inside the group; k is a Value node keyed per frame (px_follow)."""
    g = bpy.data.node_groups.new("k3d_px_" + name, "GeometryNodeTree")
    g.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    g.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    N = g.nodes; Lk = g.links.new
    gi = N.new("NodeGroupInput"); go = N.new("NodeGroupOutput")
    oi = N.new("GeometryNodeObjectInfo"); oi.transform_space = "RELATIVE"; oi.inputs["Object"].default_value = cam
    kv = N.new("ShaderNodeValue"); kv.name = "k"; kv.outputs[0].default_value = 0.002
    pos = N.new("GeometryNodeInputPosition")
    dist = N.new("ShaderNodeVectorMath"); dist.operation = "DISTANCE"; Lk(pos.outputs[0], dist.inputs[0]); Lk(oi.outputs["Location"], dist.inputs[1])
    mul = N.new("ShaderNodeMath"); mul.operation = "MULTIPLY"; Lk(dist.outputs["Value"], mul.inputs[0]); Lk(kv.outputs[0], mul.inputs[1])
    sm = N.new("GeometryNodeSetMaterial"); sm.inputs["Material"].default_value = mat
    if kind == "line":
        m2c = N.new("GeometryNodeMeshToCurve"); Lk(gi.outputs[0], m2c.inputs["Mesh"])
        prof = N.new("GeometryNodeCurvePrimitiveCircle"); prof.mode = "RADIUS"; prof.inputs["Resolution"].default_value = 8
        prof.inputs["Radius"].default_value = 0.5
        c2m = N.new("GeometryNodeCurveToMesh"); Lk(m2c.outputs[0], c2m.inputs["Curve"]); Lk(prof.outputs["Curve"], c2m.inputs["Profile Curve"])
        Lk(mul.outputs[0], c2m.inputs["Scale"])
        Lk(c2m.outputs[0], sm.inputs["Geometry"])
    else:
        m2p = N.new("GeometryNodeMeshToPoints"); Lk(gi.outputs[0], m2p.inputs["Mesh"])
        ico = N.new("GeometryNodeMeshIcoSphere"); ico.inputs["Radius"].default_value = 0.5; ico.inputs["Subdivisions"].default_value = 2
        iop = N.new("GeometryNodeInstanceOnPoints"); Lk(m2p.outputs[0], iop.inputs["Points"]); Lk(ico.outputs["Mesh"], iop.inputs["Instance"])
        Lk(mul.outputs[0], iop.inputs["Scale"])
        rl = N.new("GeometryNodeRealizeInstances"); Lk(iop.outputs[0], rl.inputs["Geometry"])
        Lk(rl.outputs[0], sm.inputs["Geometry"])
    Lk(sm.outputs[0], go.inputs[0])
    return g


def _px_object(name, V, E, s, ln, cols, kind, cam, px, strength, draw, fade, soft, dash, light):
    me = bpy.data.meshes.new(name); me.from_pydata([tuple(v) for v in V], [tuple(e) for e in E], [])
    o = bpy.data.objects.new(name, me); bpy.context.scene.collection.objects.link(o)
    a = me.attributes.new("ms", "FLOAT", "POINT"); a.data.foreach_set("value", np.asarray(s, np.float32))
    a = me.attributes.new("mlen", "FLOAT", "POINT"); a.data.foreach_set("value", np.asarray(ln, np.float32))
    a = me.attributes.new("mcol", "FLOAT_COLOR", "POINT"); a.data.foreach_set("color", np.asarray(cols, np.float32).ravel())
    mat = _b._mind_material(dashed=dash is not None)
    mod = o.modifiers.new("px", "NODES"); mod.node_group = _px_group(kind, cam, mat, o.name)
    o["px"] = float(px)
    o["draw"], o["fade"], o["strength"], o["soft"] = float(draw), float(fade), float(strength), float(soft)
    o["dash"], o["duty"] = (float(dash[0] + dash[1]), float(dash[0] / (dash[0] + dash[1]))) if dash else (1.0, 1.0)
    o.visible_shadow = False; o.visible_diffuse = light; o.visible_glossy = True
    px_follow(o, cam)
    return o


def px_follow(o, cam, frames=None):
    """Key k of a px_line / px_points object from the camera's lens every frame (k = px / 1080 * visible height per
    metre of distance). Call again if the camera's lens keys change after the line was made."""
    s = bpy.context.scene; frames = list(frames or range(s.frame_start, s.frame_end + 1))
    sock = o.modifiers["px"].node_group.nodes["k"].outputs[0]
    for f in frames:
        s.frame_set(f)
        sock.default_value = o["px"] / 1080.0 * (cam.data.sensor_width * 1080 / 1920) / cam.data.lens
        sock.keyframe_insert("default_value", frame=f)


def densify(P, max_seg=None):
    """Insert points so no segment is longer than max_seg metres (default: 1/300 of the length). px lines need it:
    thickness is set per point, so a long segment passing near the lens would swell."""
    P = np.asarray(P, float)
    L = np.linalg.norm(np.diff(P, axis=0), axis=1)
    if max_seg is None: max_seg = max(L.sum() / 300.0, 1e-6)
    out = [P[0]]
    for i in range(len(P) - 1):
        k = max(1, int(math.ceil(L[i] / max_seg)))
        for j in range(1, k + 1): out.append(P[i] + (P[i + 1] - P[i]) * j / k)
    return np.array(out)


def px_line(points, cam, px=2.0, closed=False, dashed=None, color=MIND, colors=None, strength=5.0, draw=1.0,
            fade=1.0, soft=0.02, light=False, name="px_line", max_seg=None):
    """mind_line whose thickness is px pixels on a 1080 frame at every distance (scale jumps). Same keys as mind_line:
    mind_key(o, frames, draw=..., fade=...). The camera's lens animation must exist before this is called."""
    P = np.asarray(points, float)
    if closed: P = np.vstack([P, P[:1]])
    P = densify(P, max_seg)
    n = len(P); L = np.linalg.norm(np.diff(P, axis=0), axis=1); cum = np.concatenate([[0], np.cumsum(L)]); tot = max(cum[-1], 1e-9)
    E = [(i, i + 1) for i in range(n - 1)]
    pc = _b._colors(n - 1 if closed else n, color, colors)
    if closed: pc = np.vstack([pc, pc[:1]])
    return _px_object(name, P, E, cum / tot, cum, pc, "line", cam, px, strength, draw, fade, soft, dashed, light)


def px_points(xyz, cam, px=6.0, color=MIND, colors=None, strength=3.0, draw=1.0, fade=1.0, soft=0.02, order=None,
              light=False, name="px_points"):
    """mind_points of constant pixel size; draw reveals them along order."""
    P = np.asarray(xyz, float).reshape(-1, 3); n = len(P)
    if order is None: s = np.arange(n) / max(1, n - 1)
    else:
        s = np.asarray(order, float); s = (s - s.min()) / max(1e-9, s.max() - s.min())
    return _px_object(name, P, [], s, s, _b._colors(n, color, colors), "points", cam, px, strength, draw, fade, soft, None, light)



# ============================================================================ light walls
def _wall_material(name="k3d_wall"):
    """Emission + transparency for a standing wall of light: bright at the foot, fading upward (mesh attribute h 0..1),
    revealed along its length (attribute t 0..1) up to object prop draw, scaled by props col / strength / fade."""
    if name in bpy.data.materials: return bpy.data.materials[name]
    m, nt = _b._nodes(name)
    out = _b._n(nt, "ShaderNodeOutputMaterial"); em = _b._n(nt, "ShaderNodeEmission"); tr = _b._n(nt, "ShaderNodeBsdfTransparent")
    mix = _b._n(nt, "ShaderNodeMixShader")
    ob = lambda nm: _b._n(nt, "ShaderNodeAttribute", attribute_type="OBJECT", attribute_name=nm)
    ge = lambda nm: _b._n(nt, "ShaderNodeAttribute", attribute_type="GEOMETRY", attribute_name=nm)
    def op(kind, a, b=None, val=None):
        n = _b._n(nt, "ShaderNodeMath"); n.operation = kind
        for i, x in enumerate((a, b)):
            if x is None: continue
            if isinstance(x, (int, float)): n.inputs[i].default_value = x
            else: nt.links.new(x, n.inputs[i])
        return n.outputs[0]
    h = ge("h").outputs["Fac"]; t = ge("t").outputs["Fac"]
    grad = op("POWER", op("SUBTRACT", 1.0, h), 2.2)                       # (1-h)^2.2
    shown = op("LESS_THAN", t, ob("draw").outputs["Fac"])
    alpha = op("MULTIPLY", op("MULTIPLY", grad, shown), ob("fade").outputs["Fac"])
    nt.links.new(ob("col").outputs["Color"], em.inputs["Color"]); nt.links.new(ob("strength").outputs["Fac"], em.inputs["Strength"])
    nt.links.new(op("MINIMUM", alpha, 1.0), mix.inputs[0]); nt.links.new(tr.outputs[0], mix.inputs[1]); nt.links.new(em.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], out.inputs[0])
    return m


def light_wall(points, height, color=MIND, strength=3.0, draw=1.0, fade=1.0, closed=False, name="wall", shadows=False):
    """A standing wall of light along a polyline on the ground (points: xyz on the surface, metres): height metres
    tall, brightest at the foot and fading upward; key draw (reveal along its length) and fade with fade_key.
    Reads as a physical thing in the place, where a line on the ground reads as a mark on a map."""
    P = np.asarray(points, float)
    if closed: P = np.vstack([P, P[:1]])
    L = np.linalg.norm(np.diff(P, axis=0), axis=1); cum = np.concatenate([[0], np.cumsum(L)]); tt = cum / max(cum[-1], 1e-9)
    n = len(P); V = np.vstack([P, P + [0, 0, height]])
    F = [(i, i + 1, n + i + 1, n + i) for i in range(n - 1)]
    me = bpy.data.meshes.new(name); me.from_pydata([tuple(v) for v in V], [], F); me.update()
    for nm, vals in (("t", np.concatenate([tt, tt])), ("h", np.concatenate([np.zeros(n), np.ones(n)]))):
        at = me.attributes.new(nm, "FLOAT", "POINT"); at.data.foreach_set("value", vals.astype(np.float32))
    o = bpy.data.objects.new(name, me); bpy.context.scene.collection.objects.link(o)
    me.materials.append(_wall_material())
    c = _b._colors(1, color, None)[0]
    o["col"] = list(c[:3]) + [1.0]; o["strength"] = strength; o["draw"] = draw; o["fade"] = fade
    if not shadows:
        o.visible_shadow = False
        try: o.visible_diffuse = False; o.visible_glossy = True
        except Exception: pass
    return o


def beam(xyz, height, cam, px=2.0, color=MIND, strength=8.0, name="beam"):
    """A thin vertical beam of light from a ground point, constant pixel width, fading to nothing at the top."""
    base = np.asarray(xyz, float); P = [base + [0, 0, height * k] for k in np.linspace(0, 1, 24)]
    c = np.array(_b._colors(1, color, None))[0][:3]
    cols = [tuple(c * (1 - k) ** 1.6) + (1.0,) for k in np.linspace(0, 1, 24)]
    return px_line(P, cam, px=px, colors=cols, strength=strength, name=name, max_seg=height / 23.0 + 1e-6)
