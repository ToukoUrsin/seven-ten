"""k3d_base: a small Blender core (Blender 5.2, Cycles on CPU, AgX, OIDN): scene, camera, lights, materials,
keyframes. World units are metres, +Z up. Everything animated is keyed from Python."""
import os, sys, json, math, time, argparse, pathlib, warnings
import numpy as np

try:
    import bpy
    from mathutils import Matrix, Vector, Quaternion
except ImportError:
    bpy = None

LIB = pathlib.Path(__file__).resolve().parent
KIT = LIB.parent
FONTS = KIT / "fonts"
OUT = pathlib.Path(os.environ.get("K3D_OUT", "/tmp/k3d"))
FPS = int(os.environ.get("K3D_FPS", "24"))
MIND = "#F2EDE3"

def log(*a):
    print("[k3d]", *a, flush=True)


# ============================================================================ colour + small maths
def srgb(r, g, b):
    """sRGB 0-255 -> linear RGBA tuple."""
    f = lambda c: (c / 255 / 12.92) if c / 255 <= 0.04045 else ((c / 255 + 0.055) / 1.055) ** 2.4
    return (f(r), f(g), f(b), 1.0)


def hexc(h):
    h = h.lstrip("#")
    return srgb(int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


def ease(u, kind="inout"):
    """0..1 -> 0..1. inout = smootherstep (zero velocity and acceleration at both ends), in, out, linear, soft."""
    u = np.clip(np.asarray(u, float), 0.0, 1.0)
    if kind == "linear": return u
    if kind == "in": return u ** 3
    if kind == "out": return 1 - (1 - u) ** 3
    if kind == "soft": return 0.55 * u + 0.45 * u * u * u * (u * (6 * u - 15) + 10)     # never quite stops: for arcs that run through cuts
    return u * u * u * (u * (6 * u - 15) + 10)


def _smooth(y, sigma):
    """Gaussian along axis 0 (sigma in samples), edges reflected."""
    if not sigma or sigma <= 0: return np.asarray(y, float)
    y = np.asarray(y, float); r = int(math.ceil(3 * sigma))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2); k /= k.sum()
    pad = np.concatenate([y[r:0:-1], y, y[-2:-r - 2:-1]], 0)
    out = np.zeros_like(y)
    for j, w in enumerate(k): out += w * pad[j:j + len(y)]
    return out


def interp_cubic(ts, y, t):
    """Cubic Hermite (finite-difference tangents) of y(ts) at times t. y (T, ...) -> (len(t), ...)."""
    ts = np.asarray(ts, float); y = np.asarray(y, float); t = np.clip(np.atleast_1d(np.asarray(t, float)), ts[0], ts[-1])
    i = np.clip(np.searchsorted(ts, t, side="right") - 1, 0, len(ts) - 2)
    h = ts[i + 1] - ts[i]; u = (t - ts[i]) / h
    m = np.gradient(y, ts, axis=0)
    sh = (-1,) + (1,) * (y.ndim - 1); u = u.reshape(sh); h = h.reshape(sh)
    return ((2 * u ** 3 - 3 * u ** 2 + 1) * y[i] + (u ** 3 - 2 * u ** 2 + u) * h * m[i]
            + (-2 * u ** 3 + 3 * u ** 2) * y[i + 1] + (u ** 3 - u ** 2) * h * m[i + 1])


def interp_quat(ts, Q, t):
    """Slerp of unit quaternions Q (T, ..., 4; any convention) at times t, made sign-continuous first."""
    ts = np.asarray(ts, float); Q = np.array(Q, float); t = np.clip(np.atleast_1d(np.asarray(t, float)), ts[0], ts[-1])
    d = np.sign(np.sum(Q[1:] * Q[:-1], -1)); d[d == 0] = 1
    Q[1:] *= np.cumprod(d, 0)[..., None]
    i = np.clip(np.searchsorted(ts, t, side="right") - 1, 0, len(ts) - 2)
    u = ((t - ts[i]) / (ts[i + 1] - ts[i])).reshape((-1,) + (1,) * (Q.ndim - 1))
    a, b = Q[i], Q[i + 1]
    c = np.clip(np.sum(a * b, -1, keepdims=True), -1, 1); th = np.arccos(c); s = np.sin(th)
    lin = s < 1e-5
    s = np.where(lin, 1.0, s)
    out = np.where(lin, (1 - u) * a + u * b, (np.sin((1 - u) * th) * a + np.sin(u * th) * b) / s)
    return out / np.linalg.norm(out, axis=-1, keepdims=True)



def args(extra=None, argv=None):
    """Parse the scene contract after `--`. `extra(parser)` may add scene-specific options."""
    if argv is None:
        argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    p = argparse.ArgumentParser()
    p.add_argument("--frames", default=None, help="A-B[:step] or a,b,c")
    p.add_argument("--frame", type=int, default=None)
    p.add_argument("--out", default=None)
    p.add_argument("--pct", type=int, default=100)
    p.add_argument("--spp", type=int, default=64)
    p.add_argument("--res", default="1920x1080")
    p.add_argument("--threads", type=int, default=0)
    p.add_argument("--device", default=None, help="OPTIX | CPU (default: OptiX when a GPU is there)")
    p.add_argument("--step", type=int, default=None)
    p.add_argument("--no-render", action="store_true", help="build only (anchors, checks)")
    p.add_argument("--save-blend", default=None)
    if extra: extra(p)
    a, _ = p.parse_known_args(argv)
    fr = []
    if a.frame is not None: fr = [a.frame]
    elif a.frames:
        for part in a.frames.split(","):
            rng, _, st = part.partition(":")
            lo, _, hi = rng.partition("-")
            fr += list(range(int(lo), int(hi or lo) + 1, int(st or a.step or 1)))
    a.frame_list = fr
    a.res = tuple(int(v) for v in a.res.lower().split("x"))
    return a


def _device(scene, want):
    want = (want or "OPTIX").upper()
    if want != "CPU":
        try:
            prefs = bpy.context.preferences.addons["cycles"].preferences
            for t in ("OPTIX", "CUDA"):
                try:
                    prefs.compute_device_type = t
                except TypeError:
                    continue
                (prefs.refresh_devices if hasattr(prefs, "refresh_devices") else prefs.get_devices)()
                if any(d.type == t for d in prefs.devices):
                    for d in prefs.devices: d.use = (d.type == t)
                    scene.cycles.device = "GPU"
                    return t
        except Exception as e:
            log("no GPU:", e)
    scene.cycles.device = "CPU"
    return "CPU"


def render(a=None, scene=None, frames=None):
    """Render a.frame_list (or `frames`, default: the scene's range) in this process to a.out/f####.png.
    Existing frames are skipped. Prints seconds per frame."""
    a = a or args(); scene = scene or bpy.context.scene
    frames = list(frames or a.frame_list or range(scene.frame_start, scene.frame_end + 1))
    out = pathlib.Path(a.out or (OUT / "tmp" / pathlib.Path(sys.argv[sys.argv.index("-P") + 1]).stem if "-P" in sys.argv else OUT / "tmp"))
    out.mkdir(parents=True, exist_ok=True)
    r, c = scene.render, scene.cycles
    r.resolution_x, r.resolution_y, r.resolution_percentage = a.res[0], a.res[1], a.pct
    c.samples = a.spp
    c.adaptive_min_samples = max(8, a.spp // 6)
    dev = _device(scene, a.device)
    c.denoising_use_gpu = dev != "CPU"
    if a.threads: r.threads_mode, r.threads = "FIXED", a.threads
    if a.save_blend: bpy.ops.wm.save_as_mainfile(filepath=a.save_blend)
    if a.no_render: return
    log("render %d frames -> %s  %dx%d @%d%%  %d spp  %s" % (len(frames), out, a.res[0], a.res[1], a.pct, a.spp, dev))
    t_all, n = time.time(), 0
    for f in frames:
        dst = out / ("f%04d.png" % f)
        if dst.exists() and dst.stat().st_size > 0: continue
        t0 = time.time()
        scene.frame_set(f)
        r.filepath = str(out / ("tmp_%d_f%04d" % (os.getpid(), f)))
        bpy.ops.render.render(write_still=True)
        os.replace(r.filepath + ".png", dst)
        n += 1
        log("frame %d done in %.1f s  (%d/%d, avg %.1f s/frame)" % (f, time.time() - t0, n, len(frames), (time.time() - t_all) / n))
    log("done: %d frames, %.1f s" % (n, time.time() - t_all))


# ============================================================================ scene, look, lights
def _set_enum(obj, prop, options):
    for o in options:
        try:
            setattr(obj, prop, o); return o
        except TypeError as e:
            err = e
    log("could not set %s: %s" % (prop, err))


def new_scene(res=(1920, 1080), exposure=0.35, look="punchy", bloom=0.22, bloom_size=0.45, bloom_threshold=1.2,
              rig=True, motion_blur=True, frames=(1, 1)):
    """Empty scene with the film's look: black world, AgX + a contrasty look, Cycles (OIDN, adaptive, persistent
    data), 180 degree motion blur, soft bloom in the compositor, and the default light rig (see light_rig)."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    s = bpy.context.scene
    try: bpy.context.preferences.edit.keyframe_new_interpolation_type = "LINEAR"
    except Exception: pass
    s.render.engine = "CYCLES"
    s.render.fps = FPS
    s.frame_start, s.frame_end = frames
    r, c = s.render, s.cycles
    r.resolution_x, r.resolution_y = res
    r.image_settings.file_format = "PNG"; r.image_settings.color_mode = "RGB"; r.image_settings.color_depth = "8"
    r.image_settings.compression = 30
    r.dither_intensity = 1.0                               # gradients into black without banding
    r.use_persistent_data = True
    r.use_motion_blur = motion_blur; r.motion_blur_shutter = 0.5; r.motion_blur_position = "CENTER"
    r.film_transparent = False
    c.use_adaptive_sampling = True; c.adaptive_threshold = 0.012
    c.use_denoising = True
    _set_enum(c, "denoiser", ["OPENIMAGEDENOISE"]); _set_enum(c, "denoising_input_passes", ["RGB_ALBEDO_NORMAL"])
    _set_enum(c, "denoising_prefilter", ["ACCURATE"])
    c.max_bounces = 6; c.diffuse_bounces = 2; c.glossy_bounces = 4; c.transmission_bounces = 4; c.transparent_max_bounces = 8
    c.caustics_reflective = False; c.caustics_refractive = False
    c.sample_clamp_indirect = 4.0; c.sample_clamp_direct = 0.0
    c.blur_glossy = 0.5
    c.filter_width = 1.5
    w = bpy.data.worlds.new("black"); s.world = w
    nt = _tree(w); nt.nodes.clear()
    bg = nt.nodes.new("ShaderNodeBackground"); bg.inputs["Color"].default_value = (0, 0, 0, 1); bg.inputs["Strength"].default_value = 0.0
    nt.links.new(bg.outputs[0], nt.nodes.new("ShaderNodeOutputWorld").inputs[0])
    vs = s.view_settings
    _set_enum(vs, "view_transform", ["AgX", "Filmic", "Standard"])
    names = {"high": ["AgX - High Contrast", "High Contrast"], "medium": ["AgX - Medium High Contrast", "Medium High Contrast"],
             "punchy": ["AgX - Punchy", "Punchy"], "base": ["AgX - Base Contrast", "Base Contrast", "None"]}
    _set_enum(vs, "look", names.get(look, [look]) + ["None"])
    vs.exposure = exposure
    if bloom: set_bloom(bloom, bloom_size, bloom_threshold, scene=s)
    if rig: light_rig()
    return s


def _tree(idblock):
    if getattr(idblock, "node_tree", None) is None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore"); idblock.use_nodes = True
    return idblock.node_tree


def set_bloom(strength=0.35, size=0.45, threshold=1.0, scene=None):
    """Compositor glare (bloom) on the denoised picture. strength 0 removes it."""
    s = scene or bpy.context.scene
    t = bpy.data.node_groups.get("k3d_comp") or bpy.data.node_groups.new("k3d_comp", "CompositorNodeTree")
    t.nodes.clear()
    if not any(i.in_out == "OUTPUT" for i in t.interface.items_tree):
        t.interface.new_socket(name="Image", in_out="OUTPUT", socket_type="NodeSocketColor")
    rl = t.nodes.new("CompositorNodeRLayers"); rl.scene = s
    out = t.nodes.new("NodeGroupOutput")
    src = rl.outputs["Image"]
    if strength:
        g = t.nodes.new("CompositorNodeGlare")
        for k, v in (("Type", "Bloom"), ("Quality", "High"), ("Threshold", threshold), ("Smoothness", 0.3),
                     ("Strength", strength), ("Saturation", 1.0), ("Size", size), ("Clamp", True), ("Maximum", 30.0)):
            try: g.inputs[k].default_value = v
            except Exception as e: log("glare input", k, e)
        t.links.new(src, g.inputs["Image"]); src = g.outputs["Image"]
    t.links.new(src, out.inputs[0])
    s.compositing_node_group = t
    s.render.use_compositing = True
    return t


def look_at_quat(pos, target, roll=0.0):
    """Rotation of a Blender camera or light at pos looking at target (-Z forward, +Y up)."""
    d = Vector(target) - Vector(pos)
    q = d.to_track_quat("-Z", "Y")
    if roll: q = q @ Quaternion((0, 0, 1), roll)
    return q


def light(name, pos, target, power, kind="AREA", size=(0.3, 0.3), color=(1, 1, 1), spread=None, cone=None,
          blend=0.5, radius=0.05, camera=False, diffuse=True, glossy=True):
    """A light looking at target. kind AREA (size (w,h), spread deg) | SPOT (cone deg, blend, radius) | DISK.
    camera=False keeps the lamp itself out of the lens (it still lights and still shows in reflections)."""
    L = bpy.data.lights.new(name, "SPOT" if kind == "SPOT" else "AREA")
    L.energy = power; L.color = color[:3]
    if kind == "SPOT":
        L.spot_size = math.radians(cone or 45); L.spot_blend = blend; L.shadow_soft_size = radius
    else:
        L.shape = "DISK" if kind == "DISK" else "RECTANGLE"
        L.size = size[0]
        if kind != "DISK": L.size_y = size[1]
        if spread: L.spread = math.radians(spread)
    o = bpy.data.objects.new(name, L); bpy.context.scene.collection.objects.link(o)
    o.location = pos; o.rotation_mode = "QUATERNION"; o.rotation_quaternion = look_at_quat(pos, target)
    o.visible_camera = camera; o.visible_diffuse = diffuse; o.visible_glossy = glossy
    return o


RIG = {}


def _rim_col():
    c = bpy.data.collections.get("k3d_rim")
    return c or bpy.data.collections.new("k3d_rim")


def rim_receive(obj, on=True):
    """Rim strips and the reflection card light only objects registered here (the robot and blocks are by
    default), so the counter, mat, boxes and floor stay black outside the key's pool."""
    c = _rim_col()
    if on and obj.name not in c.objects: c.objects.link(obj)
    if not on and obj.name in c.objects: c.objects.unlink(obj)


def _link_to_rim(light_obj):
    try: light_obj.light_linking.receiver_collection = _rim_col()
    except Exception as e: log("light linking not available:", e)


def aim_key(target=(0.33, 0.0, 0.03), pool=0.45, power=None, pos=None, soft=0.6):
    """Flag the key: it lands on `target` and falls to black `pool` metres from it (spot cone from the distance)."""
    k = RIG["key"]
    if pos is not None: k.location = pos
    d = (Vector(target) - Vector(k.location)).length
    k.rotation_quaternion = look_at_quat(k.location, target)
    k.data.spot_size = 2 * math.atan2(pool, d); k.data.spot_blend = soft
    if power is not None: k.data.energy = power
    return k



def light_rig(key=1.0, rim=1.0, top=1.0, target=(0.33, 0.0, 0.03), pool=0.45):
    """Default rig, returned as {"key","rim_l","rim_r","top"} and kept in k3d.RIG (objects: change .data.energy,
    move them, key them with k3d.key(RIG["key"].data, "energy", frames, watts), or delete them).
    key: one hard-ish warm spot from high front left, flagged: it lands on `target` and is black `pool` metres
    away (re-aim per shot with aim_key). rim_l / rim_r: two cool strips behind the robot; top: a dim overhead
    card seen only in reflections. Rims and card light only the robot and the blocks (see rim_receive)."""
    global RIG
    R = RIG = {}
    R["key"] = light("key", (1.25, 1.35, 2.5), target, 120 * key, "SPOT", cone=20, blend=0.6, radius=0.07, color=(1.0, 0.93, 0.84))
    aim_key(target, pool)
    R["rim_l"] = light("rim_l", (-1.25, 1.35, 0.75), (0.0, 0.0, 0.2), 120 * rim, "AREA", size=(0.08, 2.2), color=(0.70, 0.84, 1.0), spread=110)
    R["rim_r"] = light("rim_r", (-1.25, -1.35, 0.75), (0.0, 0.0, 0.2), 150 * rim, "AREA", size=(0.08, 2.2), color=(0.70, 0.84, 1.0), spread=110)
    R["top"] = light("top", (0.3, 0.0, 2.6), (0.3, 0.0, 0.0), 5 * top, "AREA", size=(2.4, 1.2), color=(0.9, 0.95, 1.0), diffuse=False)
    for k in ("rim_l", "rim_r", "top"): _link_to_rim(R[k])
    return R


# ============================================================================ keys + camera
def key(target, path, frames, values, index=-1):
    """Dense keys: for each frame set target.<path> (or a custom property with path '["name"]') and key it."""
    custom = path.startswith("[")
    for f, v in zip(frames, values):
        if custom: target[path[2:-2]] = float(v)
        elif index >= 0: getattr(target, path)[index] = v
        else: setattr(target, path, v)
        target.keyframe_insert(path, index=index, frame=float(f)) if index >= 0 else target.keyframe_insert(path, frame=float(f))


def _drift(frames, amount, seed):
    """Deterministic handheld drift: (pos offsets m (n,3), rot offsets rad (n,3)), sums of slow sines."""
    rng = np.random.default_rng(seed); t = np.asarray(frames, float) / FPS
    def band(n):
        fr = rng.uniform(0.07, 0.55, (n, 3)); ph = rng.uniform(0, 2 * np.pi, (n, 3)); am = rng.uniform(0.4, 1.0, (n, 3)) / fr ** 0.5
        return (am[None] * np.sin(2 * np.pi * fr[None] * t[:, None, None] + ph[None])).sum(1) / n
    return band(5) * 0.0025 * amount, band(5) * math.radians(0.10) * amount


def camera(name="cam", pos=(2.0, -0.6, 0.5), target=(0.2, 0, 0.1), lens=50, fstop=4.0, focus=None, sensor=36.0, active=True):
    """Camera with a real lens. focus: None = the target point, a number = metres, an object, or an xyz."""
    cd = bpy.data.cameras.new(name); cd.sensor_width = sensor; cd.sensor_fit = "HORIZONTAL"; cd.lens = lens
    cd.clip_start, cd.clip_end = 0.005, 200
    cd.dof.use_dof = True; cd.dof.aperture_fstop = fstop; cd.dof.aperture_blades = 9
    o = bpy.data.objects.new(name, cd); bpy.context.scene.collection.objects.link(o)
    o.rotation_mode = "QUATERNION"; o.location = pos; o.rotation_quaternion = look_at_quat(pos, target)
    _focus(o, focus if focus is not None else target, pos, target)
    if active: bpy.context.scene.camera = o
    return o


def project(pos, target, lens, pts, sensor=36.0):
    """Where world points land in the 1920x1080 picture for a camera at pos aimed at target (no roll, no drift).
    Returns x[n], y[n] in pixels (origin top left) and depth[n] in metres. Use it to fit a frame before rendering."""
    pos = np.asarray(pos, float); pts = np.atleast_2d(np.asarray(pts, float))
    f = np.asarray(target, float) - pos; f /= np.linalg.norm(f)
    r = np.cross(f, [0, 0, 1.0]); r /= np.linalg.norm(r); u = np.cross(r, f)
    v = pts - pos; z = v @ f; k = lens / sensor * 1920.0
    return 960 + (v @ r) / z * k, 540 - (v @ u) / z * k, z


def aim_for(pos, lens, x_point, x_px, y_point, y_px, sensor=36.0):
    """The aim target that puts world point x_point at pixel column x_px and world point y_point at pixel row y_px
    (1920x1080) for a camera at pos. Keeps a subject out of the caption zone whatever the camera does."""
    pos = np.asarray(pos, float); xp = np.asarray(x_point, float); yp = np.asarray(y_point, float)
    t = (xp + yp) / 2; k = lens / sensor * 1920.0
    for _ in range(12):
        f = t - pos; dist = np.linalg.norm(f); f /= dist
        r = np.cross(f, [0, 0, 1.0]); r /= np.linalg.norm(r); u = np.cross(r, f)
        x = project(pos, t, lens, xp, sensor)[0][0]; y = project(pos, t, lens, yp, sensor)[1][0]
        t = t + r * (x - x_px) * dist / k + u * (y_px - y) * dist / k
    return t


def _focus(cam, focus, pos, target):
    d = cam.data.dof
    if hasattr(focus, "matrix_world"): d.focus_object = focus; return None
    d.focus_object = None
    if isinstance(focus, (int, float)): d.focus_distance = float(focus)
    else:
        fwd = (Vector(target) - Vector(pos)).normalized()
        d.focus_distance = max(0.01, (Vector(focus) - Vector(pos)).dot(fwd))
    return d.focus_distance


def camera_move(cam, keys, easing="inout", drift=0.0, seed=1):
    """Dense camera keys from waypoints. keys = [{"frame": f, "pos": xyz, "target": xyz, "lens": mm, "fstop": f,
    "focus": xyz | metres, "roll": rad}, ...] (pos and target required in the first key; later keys inherit).
    One ease over the whole move (easing: inout | in | out | linear), a smooth spline through the waypoints.
    drift > 0 adds a tiny deterministic handheld drift (1.0 = about 2 mm and 0.1 degree)."""
    K = []; last = {"lens": cam.data.lens, "fstop": cam.data.dof.aperture_fstop, "roll": 0.0, "focus": None}
    for k in keys:
        last = {**last, **k}; K.append(dict(last))
    f0, f1 = int(K[0]["frame"]), int(K[-1]["frame"])
    frames = np.arange(f0, f1 + 1)
    kt = np.array([k["frame"] for k in K], float)
    tt = f0 + ease((frames - f0) / max(1, f1 - f0), easing) * (f1 - f0)
    def track(name, dim):
        v = np.array([np.atleast_1d(np.asarray(k[name], float)) for k in K]).reshape(len(K), dim)
        return interp_cubic(kt, v, tt) if len(K) > 2 else v[0] + (v[-1] - v[0]) * ((tt - f0) / max(1, f1 - f0))[:, None]
    pos, tgt = track("pos", 3), track("target", 3)
    lens, fst, roll = track("lens", 1)[:, 0], track("fstop", 1)[:, 0], track("roll", 1)[:, 0]
    foc = None
    if all(k["focus"] is None or not isinstance(k["focus"], (int, float)) for k in K):
        fp = np.array([np.asarray(k["focus"] if k["focus"] is not None else k["target"], float) for k in K])
        fpt = interp_cubic(kt, fp, tt) if len(K) > 2 else fp[0] + (fp[-1] - fp[0]) * ((tt - f0) / max(1, f1 - f0))[:, None]
        fw = tgt - pos; fw /= np.linalg.norm(fw, axis=1, keepdims=True)
        foc = np.maximum(0.01, np.sum((fpt - pos) * fw, 1))
    else:
        foc = track("focus", 1)[:, 0]
    dp, dr = _drift(frames, drift, seed) if drift else (np.zeros((len(frames), 3)), np.zeros((len(frames), 3)))
    cam.data.dof.focus_object = None
    prev = None
    for i, f in enumerate(frames):
        q = look_at_quat(pos[i], tgt[i], roll[i])
        if drift: q = q @ Quaternion((1, 0, 0), dr[i, 0]) @ Quaternion((0, 1, 0), dr[i, 1]) @ Quaternion((0, 0, 1), dr[i, 2] * 0.5)
        if prev is not None and q.dot(prev) < 0: q.negate()
        prev = q.copy()
        cam.location = Vector(pos[i]) + (q @ Vector(dp[i]) if drift else Vector((0, 0, 0)))
        cam.rotation_quaternion = q
        cam.keyframe_insert("location", frame=int(f)); cam.keyframe_insert("rotation_quaternion", frame=int(f))
        cam.data.lens = lens[i]; cam.data.keyframe_insert("lens", frame=int(f))
        cam.data.dof.aperture_fstop = fst[i]; cam.data.dof.keyframe_insert("aperture_fstop", frame=int(f))
        cam.data.dof.focus_distance = foc[i]; cam.data.dof.keyframe_insert("focus_distance", frame=int(f))
    return frames


# ============================================================================ materials
def _nodes(name):
    m = bpy.data.materials.new(name); nt = _tree(m); nt.nodes.clear()
    return m, nt


def _n(nt, typ, **kw):
    n = nt.nodes.new(typ)
    for k, v in kw.items():
        if k in n.inputs: n.inputs[k].default_value = v
        else: setattr(n, k, v)
    return n


def pbr(name, base, metallic=0.0, rough=0.5, rough_var=0.06, var_scale=35.0, bevel=0.0007, bump=0.0, bump_scale=900.0,
        coat=0.0, coat_rough=0.1, sheen=0.0, spec=0.5, emission=None, reuse=True):
    """Principled material with roughness variation (object-space noise), an optional fine bump, and rounded edges
    in shading (Bevel node, radius in metres) so edges catch the rim light."""
    if reuse and name in bpy.data.materials: return bpy.data.materials[name]
    m, nt = _nodes(name)
    out = _n(nt, "ShaderNodeOutputMaterial"); p = _n(nt, "ShaderNodeBsdfPrincipled")
    nt.links.new(p.outputs[0], out.inputs[0])
    p.inputs["Base Color"].default_value = base if len(base) == 4 else (*base, 1)
    p.inputs["Metallic"].default_value = metallic; p.inputs["Specular IOR Level"].default_value = spec
    p.inputs["Coat Weight"].default_value = coat; p.inputs["Coat Roughness"].default_value = coat_rough
    p.inputs["Sheen Weight"].default_value = sheen; p.inputs["Sheen Roughness"].default_value = 0.4
    tc = _n(nt, "ShaderNodeTexCoord")
    if rough_var:
        nz = _n(nt, "ShaderNodeTexNoise", Scale=var_scale, Detail=4.0, Roughness=0.6)
        mr = _n(nt, "ShaderNodeMapRange"); mr.inputs[1].default_value = 0.25; mr.inputs[2].default_value = 0.75
        mr.inputs[3].default_value = max(0.02, rough - rough_var); mr.inputs[4].default_value = min(1.0, rough + rough_var)
        nt.links.new(tc.outputs["Object"], nz.inputs["Vector"]); nt.links.new(nz.outputs[0], mr.inputs[0])
        nt.links.new(mr.outputs[0], p.inputs["Roughness"])
    else:
        p.inputs["Roughness"].default_value = rough
    nrm = None
    if bevel:
        bv = _n(nt, "ShaderNodeBevel", samples=4); bv.inputs["Radius"].default_value = bevel; nrm = bv.outputs[0]
    if bump:
        nz2 = _n(nt, "ShaderNodeTexNoise", Scale=bump_scale, Detail=2.0)
        bp = _n(nt, "ShaderNodeBump"); bp.inputs["Strength"].default_value = bump; bp.inputs["Distance"].default_value = 0.0002
        nt.links.new(tc.outputs["Object"], nz2.inputs["Vector"]); nt.links.new(nz2.outputs[0], bp.inputs["Height"])
        if nrm is not None: nt.links.new(nrm, bp.inputs["Normal"])
        nrm = bp.outputs[0]
    if nrm is not None: nt.links.new(nrm, p.inputs["Normal"])
    if emission: p.inputs["Emission Color"].default_value = emission[0]; p.inputs["Emission Strength"].default_value = emission[1]
    return m



def mesh_object(name, V, F, smooth_angle=35.0, material=None, collection=None):
    """Mesh object from vertices (n,3) and faces (triangles (m,3) array, or a list of polygons)."""
    me = bpy.data.meshes.new(name)
    if isinstance(F, np.ndarray) and F.ndim == 2 and F.shape[1] == 3:
        V = np.ascontiguousarray(V, np.float32); F = np.ascontiguousarray(F, np.int32)
        me.vertices.add(len(V)); me.vertices.foreach_set("co", V.ravel())
        me.loops.add(F.size); me.loops.foreach_set("vertex_index", F.ravel())
        me.polygons.add(len(F)); me.polygons.foreach_set("loop_start", np.arange(0, F.size, 3, dtype=np.int32))
        me.polygons.foreach_set("loop_total", np.full(len(F), 3, np.int32))
        me.update(calc_edges=True)
    else:
        me.from_pydata([tuple(map(float, v)) for v in V], [], [list(map(int, f)) for f in F]); me.update()
    if smooth_angle is not None:
        me.shade_smooth() if hasattr(me, "shade_smooth") else me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
        if smooth_angle < 180: me.set_sharp_from_angle(angle=math.radians(smooth_angle))
    o = bpy.data.objects.new(name, me)
    (collection or bpy.context.scene.collection).objects.link(o)
    if material is not None: me.materials.append(material)
    return o


def _bevel(o, width, segments=4, angle=30.0):
    b = o.modifiers.new("bevel", "BEVEL"); b.width = width; b.segments = segments
    b.limit_method = "ANGLE"; b.angle_limit = math.radians(angle); b.harden_normals = True
    try: b.miter_outer = "MITER_ARC"
    except Exception: pass
    return b


def _box_faces(lo, hi):
    x0, y0, z0 = lo; x1, y1, z1 = hi
    V = [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0), (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)]
    F = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
    return V, F


def solid_box(name, lo, hi, material=None, bevel=0.0, segments=3):
    V, F = _box_faces(lo, hi)
    c = (np.array(lo) + np.array(hi)) / 2
    o = mesh_object(name, np.array(V) - c, F, smooth_angle=30, material=material); o.location = c
    if bevel: _bevel(o, bevel, segments)
    return o


# ============================================================================ robot

def link_light(light_obj, objects_or_collection):
    """Make a light shine only on the given objects (light linking), e.g. link_light(l, robot.eye["collection"])."""
    c = objects_or_collection
    if not isinstance(c, bpy.types.Collection):
        c = bpy.data.collections.new(light_obj.name + "_receivers")
        for o in objects_or_collection: c.objects.link(o)
    light_obj.light_linking.receiver_collection = c
    return c



def _mind_material(dashed=False):
    name = "vk_mind_dash" if dashed else "vk_mind"
    if name in bpy.data.materials: return bpy.data.materials[name]
    m, nt = _nodes(name)
    out = _n(nt, "ShaderNodeOutputMaterial"); em = _n(nt, "ShaderNodeEmission"); tr = _n(nt, "ShaderNodeBsdfTransparent")
    mix = _n(nt, "ShaderNodeMixShader"); nt.links.new(tr.outputs[0], mix.inputs[1]); nt.links.new(em.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], out.inputs[0])
    def attr(nm, typ="GEOMETRY"):
        return _n(nt, "ShaderNodeAttribute", attribute_type=typ, attribute_name=nm)
    def math_(op, a, b=None, vb=None, clamp=False):
        n = _n(nt, "ShaderNodeMath", operation=op); n.use_clamp = clamp
        nt.links.new(a, n.inputs[0])
        if b is not None: nt.links.new(b, n.inputs[1])
        elif vb is not None: n.inputs[1].default_value = vb
        return n.outputs[0]
    s, draw, fade, stren = attr("ms").outputs["Fac"], attr("draw", "OBJECT").outputs["Fac"], attr("fade", "OBJECT").outputs["Fac"], attr("strength", "OBJECT").outputs["Fac"]
    soft = attr("soft", "OBJECT").outputs["Fac"]
    # mask = clamp((draw * (1 + soft) - s) / soft): a short soft front that is fully open at draw = 1
    front = math_("DIVIDE", math_("SUBTRACT", math_("MULTIPLY", draw, math_("ADD", soft, vb=1.0)), s), soft, clamp=True)
    mask = front
    if dashed:
        ph = math_("FRACT", math_("DIVIDE", attr("mlen").outputs["Fac"], attr("dash", "OBJECT").outputs["Fac"]))
        mask = math_("MULTIPLY", front, math_("LESS_THAN", ph, attr("duty", "OBJECT").outputs["Fac"]))
    nt.links.new(math_("MULTIPLY", mask, fade, clamp=True), mix.inputs[0])
    nt.links.new(attr("mcol").outputs["Color"], em.inputs["Color"])
    nt.links.new(stren, em.inputs["Strength"])
    return m


def _mind_finish(o, s, ln, cols, strength, draw, fade, soft, dash, light):
    me = o.data
    a = me.attributes.new("ms", "FLOAT", "POINT"); a.data.foreach_set("value", np.asarray(s, np.float32))
    a = me.attributes.new("mlen", "FLOAT", "POINT"); a.data.foreach_set("value", np.asarray(ln, np.float32))
    a = me.attributes.new("mcol", "FLOAT_COLOR", "POINT"); a.data.foreach_set("color", np.asarray(cols, np.float32).ravel())
    me.materials.append(_mind_material(dashed=dash is not None))
    o["draw"], o["fade"], o["strength"], o["soft"] = float(draw), float(fade), float(strength), float(soft)
    o["dash"], o["duty"] = (float(dash[0] + dash[1]), float(dash[0] / (dash[0] + dash[1]))) if dash else (1.0, 1.0)
    o.visible_shadow = False; o.visible_diffuse = light; o.visible_glossy = True
    return o


def _colors(n, color, colors):
    c = np.tile(np.asarray(hexc(color) if isinstance(color, str) else color, float)[:4], (n, 1))
    if colors is not None:
        if isinstance(colors, dict):                       # {index or slice: colour}
            for k, v in colors.items(): c[k] = hexc(v) if isinstance(v, str) else v
        else:
            cc = np.asarray([hexc(v) if isinstance(v, str) else v for v in colors], float); c[:, :cc.shape[1]] = cc
    return c


def mind_line(points, width=0.0012, closed=False, dashed=None, color=MIND, colors=None, strength=5.0, draw=1.0,
              fade=1.0, soft=0.02, sides=6, light=False, name="mind_line"):
    """A thin luminous line through points (n,3): a tube `width` metres thick, mitred corners.
    draw 0..1 draws it on along its length, fade 0..1 is its opacity; key them with mind_key().
    dashed=(dash_m, gap_m). colors: per-point list, or {index/slice: colour} to colour a subset.
    light=True lets the line light the world around it (noisier)."""
    P = np.asarray(points, float)
    if closed: P = np.vstack([P, P[:1]])
    n = len(P); seg = np.diff(P, axis=0); L = np.linalg.norm(seg, axis=1); L[L == 0] = 1e-9
    tdir = seg / L[:, None]
    tin = np.vstack([tdir[:1] if not closed else tdir[-1:], tdir]); tout = np.vstack([tdir, tdir[-1:] if not closed else tdir[:1]])
    tan = tin + tout; tn = np.linalg.norm(tan, axis=1, keepdims=True)
    tan = np.where(tn < 1e-6, tout, tan / np.maximum(tn, 1e-9))
    # parallel transport of a normal
    ref = np.array([0, 0, 1.0]) if abs(tan[0, 2]) < 0.9 else np.array([1.0, 0, 0])
    nrm = np.zeros_like(P); v = ref - tan[0] * ref.dot(tan[0]); nrm[0] = v / np.linalg.norm(v)
    for i in range(1, n):
        v = nrm[i - 1] - tan[i] * nrm[i - 1].dot(tan[i]); nv = np.linalg.norm(v)
        nrm[i] = v / nv if nv > 1e-9 else nrm[i - 1]
    bin_ = np.cross(tan, nrm)
    ang = np.linspace(0, 2 * np.pi, sides, endpoint=False)
    ring = (np.cos(ang)[None, :, None] * nrm[:, None, :] + np.sin(ang)[None, :, None] * bin_[:, None, :]) * (width / 2)
    # mitre: stretch the ring along the corner bisector
    md = tout - tin; mn = np.linalg.norm(md, axis=1, keepdims=True); md = np.where(mn > 1e-6, md / np.maximum(mn, 1e-9), 0)
    cosh = np.clip(np.sum(tan * tout, 1), 0.3, 1.0)
    ring += (np.sum(ring * md[:, None, :], -1, keepdims=True) * md[:, None, :]) * (1 / cosh - 1)[:, None, None]
    V = (P[:, None, :] + ring).reshape(-1, 3)
    i = np.arange(n - 1)[:, None]; k = np.arange(sides)[None, :]; k2 = (k + 1) % sides
    a, b, c, d = i * sides + k, i * sides + k2, (i + 1) * sides + k2, (i + 1) * sides + k
    F = np.concatenate([np.stack([a, b, c], -1).reshape(-1, 3), np.stack([a, c, d], -1).reshape(-1, 3)]).astype(np.int32)
    cum = np.concatenate([[0], np.cumsum(L)]); tot = max(cum[-1], 1e-9)
    o = mesh_object(name, V, F, smooth_angle=180)
    pc = _colors(n - 1 if closed else n, color, colors)
    if closed: pc = np.vstack([pc, pc[:1]])
    return _mind_finish(o, np.repeat(cum / tot, sides), np.repeat(cum, sides), np.repeat(pc, sides, 0), strength, draw, fade, soft, dashed, light)


_ICO = None


def _ico():
    global _ICO
    if _ICO is None:
        t = (1 + 5 ** 0.5) / 2
        V = np.array([[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t],
                      [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]], float); V /= np.linalg.norm(V[0])
        F = np.array([[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6],
                      [7, 1, 8], [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]])
        _ICO = (V, F)
    return _ICO


def mind_points(xyz, size=0.002, color=MIND, colors=None, strength=3.0, draw=1.0, fade=1.0, soft=0.02, order=None,
                light=False, name="mind_points"):
    """Luminous points (n,3), `size` metres across (a number or per-point array). draw 0..1 reveals them in
    `order` (default: the given order; pass any per-point scalar, e.g. depth, to reveal along it)."""
    P = np.asarray(xyz, float).reshape(-1, 3); n = len(P)
    if n > 20000: bv, bf = (np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], float),
                            np.array([[0, 2, 4], [2, 1, 4], [1, 3, 4], [3, 0, 4], [2, 0, 5], [1, 2, 5], [3, 1, 5], [0, 3, 5]]))
    else: bv, bf = _ico()
    sz = np.broadcast_to(np.asarray(size, float), (n,))
    V = (P[:, None, :] + bv[None] * (sz[:, None, None] / 2)).reshape(-1, 3)
    F = (bf[None] + (np.arange(n) * len(bv))[:, None, None]).reshape(-1, 3).astype(np.int32)
    if order is None: s = np.arange(n) / max(1, n - 1)
    else:
        s = np.asarray(order, float); s = (s - s.min()) / max(1e-9, s.max() - s.min())
    o = mesh_object(name, V, F, smooth_angle=180)
    return _mind_finish(o, np.repeat(s, len(bv)), np.repeat(s, len(bv)), np.repeat(_colors(n, color, colors), len(bv), 0),
                        strength, draw, fade, soft, None, light)


def mind_key(obj, frames, draw=None, fade=None, strength=None):
    """Key draw / fade / strength of a mind object: values per frame, e.g. frames=[10, 34], draw=[0, 1] gives an
    eased draw-on over frames 10..34 (dense keys, ease in and out)."""
    f0, f1 = int(frames[0]), int(frames[-1]); fr = np.arange(f0, f1 + 1)
    for nm, v in (("draw", draw), ("fade", fade), ("strength", strength)):
        if v is None: continue
        v = np.asarray(v, float); kf = np.asarray(frames, float); vals = np.zeros(len(fr))
        for i in range(len(kf) - 1):
            m = (fr >= kf[i]) & (fr <= kf[i + 1])
            vals[m] = v[i] + (v[i + 1] - v[i]) * ease((fr[m] - kf[i]) / max(1e-9, kf[i + 1] - kf[i]))
        key(obj, '["%s"]' % nm, fr, vals)


# ============================================================================ anchors
def anchors(path, items, frames=None, occlusion=True, scene=None):
    """Write anchors.json: per-frame pixel coordinates (origin top left, full 1920x1080 picture) of named points.
    items = {name: object | (object, local_xyz) | xyz | callable(frame) -> xyz}. vis = 1 when the point is inside
    the frame, in front of the lens and (occlusion=True) not hidden behind other geometry."""
    from bpy_extras.object_utils import world_to_camera_view
    s = scene or bpy.context.scene; W, H = s.render.resolution_x, s.render.resolution_y
    frames = list(frames or range(s.frame_start, s.frame_end + 1))
    res = {k: {"x": [], "y": [], "vis": [], "depth": []} for k in items}
    cur = s.frame_current
    for f in frames:
        s.frame_set(int(f)); dg = bpy.context.evaluated_depsgraph_get(); cam = s.camera
        cpos = cam.evaluated_get(dg).matrix_world.translation.copy()
        for k, it in items.items():
            own = None
            if callable(it): p = Vector(it(f))
            elif hasattr(it, "matrix_world"): own = it; p = it.evaluated_get(dg).matrix_world.translation.copy()
            elif isinstance(it, tuple) and len(it) == 2 and hasattr(it[0], "matrix_world"):
                own = it[0]; p = it[0].evaluated_get(dg).matrix_world @ Vector(it[1])
            else: p = Vector(it)
            co = world_to_camera_view(s, cam, p)
            vis = 0.0 <= co.x <= 1.0 and 0.0 <= co.y <= 1.0 and co.z > 0
            if vis and occlusion:
                d = p - cpos; dist = d.length
                hit, loc, _, _, ho, _ = s.ray_cast(dg, cpos, d.normalized(), distance=max(0.0, dist - 0.004))
                if hit and (own is None or ho.name != own.name): vis = False
            r = res[k]; r["x"].append(round(co.x * W, 2)); r["y"].append(round((1 - co.y) * H, 2)); r["vis"].append(int(vis)); r["depth"].append(round(co.z, 4))
    s.frame_set(cur)
    pathlib.Path(path).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(path).write_text(json.dumps({"res": [W, H], "fps": FPS, "frames": [int(f) for f in frames], "anchors": res}))
    return res


