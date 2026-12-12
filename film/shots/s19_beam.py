"""s19_beam.py: shot 19 of "7:10". After the quake, deep night, power out. A flashlight beam from the step searches the
dust over the fallen genkan (shoes, the umbrella stand, the clock face down in its glass), and finds the red daruma
on its side on the tile, pinned by the father's old navy slipper, one white eye.

  farm-render s19_beam.py --frames 150 --out DIR --pct 50 --spp 16 --include ../lib --include ../tex
"""
import sys, math, pathlib
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "lib"))
import numpy as np
import k3d, bpy
from mathutils import Vector, Matrix
import world as Wd
import props as Pr

def extra(p):
    p.add_argument("--vol", type=float, default=0.0)        # volumetric haze: noisy at film spp; the beam is a clean cone now
    p.add_argument("--beam", type=float, default=0.20)
    p.add_argument("--slyaw", type=float, default=2.6, help="yaw the father's slipper is dropped with (a new value bakes its own sim)")
    p.add_argument("--slrim", type=float, default=0.0, help="W of a cool rim that finds only the father's slipper, so it reads as a slipper")
    p.add_argument("--exposure", type=float, default=0.0)
    p.add_argument("--cam", type=str, default="0.02,0.90,0.05")   # on the tile, at the daruma's height
    p.add_argument("--lens", type=float, default=40.0)
    p.add_argument("--fstop", type=float, default=2.8)
    p.add_argument("--spin", type=float, default=0.0, help="deg the lying daruma is turned about its own axis (a body of revolution: same contact, the face turns to the lens)")
    p.add_argument("--ground", type=int, default=0, help="1: set the lying daruma down on the tile (its lowest point on z=0)")
    p.add_argument("--flakes", type=int, default=0, help="1: plaster comes down as flat faceted flakes, greyed with grime, not round grit")
    p.add_argument("--faceup", type=int, default=0, help="1: the daruma is turned about its own axis until its face looks at the ceiling")
    p.add_argument("--overhead", type=str, default="", help="DIST,ELEV_DEG: camera above the daruma from its base side, so its head is up in frame")
    p.add_argument("--ohlat", type=float, default=0.0, help="overhead: aim this far (m) to the daruma's side, so it sits off-centre")
    p.add_argument("--slmat", type=str, default="velour", help="the father's slipper: velour or vinyl (PU leatherette)")
    p.add_argument("--slcol", type=str, default="0.018,0.026,0.085", help="its colour (linear rgb)")
    p.add_argument("--rise", type=str, default="", help="D,ELEV: part 20/21 camera placed in front of where the risen daruma's face ends up")
    p.add_argument("--rdamp", type=float, default=0.16, help="angular damping of the daruma in the aftershock (its own sim cache if not 0.16)")
    p.add_argument("--rtorch", type=str, default="-40,0.85,0.55", help="ANG,DIST,H of the torch round the risen daruma, from the camera side")
    p.add_argument("--sldust", type=float, default=0.45, help="dust on the father's slipper (velour)")
    p.add_argument("--sldrop", type=str, default="", help="dx,dy (m) the slipper is dropped off the default point (its own sim cache)")
    p.add_argument("--zr", type=float, default=-146.0, help="deg: which way the fallen daruma points along the tile (its own sim cache if not -146)")
    p.add_argument("--moon", type=float, default=0.0, help="W of cold night light through the door glass: the dark entrance still reads, the torch is the warm pool")
    p.add_argument("--roll", type=float, default=0.0, help="Dutch roll (rad): the doll lies on its side, the world tilts with it")
    p.add_argument("--aim", type=float, default=0.045)   # aim right of the daruma: it sits on the left third
    p.add_argument("--torch", type=str, default="0.10,0.16,0.27")   # from the door side, into the lens: the beam hangs in the dust
    p.add_argument("--part", type=int, default=19, help="19 the beam finds it pinned | 20 aftershock: it rises | 21 the beam finds the slippers")
    p.add_argument("--bake", action="store_true")
a = k3d.args(extra)
N = {19: 192, 20: 144, 21: 144}[a.part]; FPS = 24
import shot as S
s = k3d.studio(frames=(1, N), exposure=a.exposure, look="punchy", bloom=0.10)
k3d.sky_fill(0.02, (0.10, 0.14, 0.32))
rng = np.random.default_rng(19)

P = Wd.genkan(dust=0.55)
for _m in ("alu", "alu_dark"):        # the door rails: brushed, not a mirror for the red doll
    _n = next(n for n in bpy.data.materials[_m].node_tree.nodes if n.type == "BSDF_PRINCIPLED"); _n.inputs["Roughness"].default_value = 0.62
Wd.exterior("dark")
for nm in ("lampshade",):
    pass
L = Wd.lights("dark")
L["moon"].data.energy = 260.0; L["moon"].location = (0.55, -3.4, 0.75)   # low moon behind the hedge: its shadows on the frosted glass
L["moon"].rotation_mode = "QUATERNION"; L["moon"].rotation_quaternion = k3d.look_at_quat(Vector((0.55, -3.4, 0.75)), Vector((0.3, 0.0, 0.45)))          # moonlight through the door glass: the genkan reads as a place, not a void
L["hall"] = k3d.light("hall_glow", (0.0, 2.6, 1.4), (0.0, 0.0, 0.3), 3.0, kind="AREA", size=(1.0, 0.8), color=(1.0, 0.70, 0.42))
# the clock fell: hide it on the wall, a fallen clock on the tile face down with glass
P["clock"].location = (-0.40, 0.30, 0.045); P["clock"].rotation_euler = (math.pi, 0.0, 0.7)
# umbrella stand on its side, umbrellas spilled
st = P["umbrella_stand"]; st.location = (-0.55, 0.32, 0.082); st.rotation_euler = (math.pi / 2, 0, 0.5)
# shoes thrown about the tile
for k, (kind, size, x, y, yaw, tilt) in enumerate([
        ("pumps", 23.5, -0.30, 0.80, 0.4, (0.0, 0.0)), ("pumps", 23.5, -0.12, 0.92, 2.0, (1.4, 0.0)),
        ("sneaker", 23.0, -0.30, 0.12, -1.2, (0.0, 0.0)), ("sneaker", 23.0, 0.38, 0.95, 2.6, (0.0, 1.5)),
        ("loafer", 26.0, -0.62, 0.86, 1.0, (0.0, 0.0)), ("loafer", 26.0, 0.48, 0.25, -2.4, (1.5, 0.0))]):
    z = 0.0 if tilt == (0.0, 0.0) else 0.04
    nm = "debris_%d" % k
    if kind == "pumps": Pr.pumps(nm, size, (x, y, 0.0), yaw, tilt=tilt, wear=0.3)
    elif kind == "sneaker": Pr.sneaker(nm, size, (x, y, 0.0), yaw, tilt=tilt, wear=0.4, mud=0.3)
    else: Pr.leather_shoe(nm, size, (x, y, 0.0), yaw, tilt=tilt, wear=0.4, color="brown")
# slippers fallen off the step
Pr.slipper("sl_mum_a", (0.36, 0.30, 0.22), 24.0, (-0.20, 1.02, 0.0), 2.4, tilt=(1.4, 0.0))
Pr.slipper("sl_kid_a", (0.75, 0.55, 0.08), 17.0, (-0.48, 0.62, 0.0), 0.9)
# glass shards from the clock
mg = Wd.simple("shard", (0.9, 0.92, 0.95), rough=0.02); mg.node_tree.nodes["Principled BSDF"].inputs["Transmission Weight"].default_value = 1.0 if "Principled BSDF" in mg.node_tree.nodes else 0
for n in mg.node_tree.nodes:
    if n.type == "BSDF_PRINCIPLED": n.inputs["Transmission Weight"].default_value = 1.0
for k in range(36):
    g = np.random.default_rng(100 + k)
    c = np.array([-0.40, 0.30]) + g.normal(0, 0.13, 2)
    if np.hypot(c[0] - 0.20, c[1] - 0.56) < 0.07: continue
    sz = g.uniform(0.006, 0.028)
    V = [(c[0] + sz * math.cos(t), c[1] + sz * math.sin(t), 0.0008) for t in np.sort(g.uniform(0, 6.28, 3))]
    sh = k3d.mesh_object("shard%d" % k, np.array(V), [(0, 1, 2)], smooth_angle=None, material=mg)
    sh.modifiers.new("sol", "SOLIDIFY").thickness = 0.0015
    sh.rotation_euler = (g.normal(0, 0.05), g.normal(0, 0.05), 0)

for k in range(0):   # the clock glass skittered this far: slivers catch the beam round the daruma
    g = np.random.default_rng(300 + k)
    c = np.array([0.20, 0.56]) + g.normal(0, 0.09, 2)
    if np.hypot(c[0] - 0.20, c[1] - 0.56) < 0.075: continue
    sz = g.uniform(0.003, 0.014)
    V = [(c[0] + sz * math.cos(t), c[1] + sz * math.sin(t), 0.0008) for t in np.sort(g.uniform(0, 6.28, 3))]
    sh = k3d.mesh_object("shard_n%d" % k, np.array(V), [(0, 1, 2)], smooth_angle=None, material=mg)
    sh.modifiers.new("sol", "SOLIDIFY").thickness = 0.0012
    sh.rotation_euler = (g.normal(0, 0.06), g.normal(0, 0.06), 0)

# the daruma on its side on the tile, the father's navy slipper fallen across it
dar = Wd.daruma(eye1=1.0, eye2=0.0, fade=0.20, wear=0.10)
ZR = math.radians(a.zr)
Wd.lying(dar, (0.20, 0.56), (math.radians(-18), math.radians(90), ZR))
if a.faceup:
    bpy.context.view_layer.update(); _Rw = dar.matrix_world.to_3x3()
    a.spin = math.degrees(math.atan2(_Rw[2][0], -_Rw[2][1])) + a.spin
    print("faceup spin", a.spin)
if a.spin:
    import mathutils as _mu0
    bpy.context.view_layer.update(); dar.matrix_world = dar.matrix_world @ _mu0.Matrix.Rotation(math.radians(a.spin), 4, "Z")
if a.ground:
    bpy.context.view_layer.update(); _mz = min((dar.matrix_world @ v.co).z for v in dar.data.vertices)
    dar.location.z -= _mz - 0.0003
    print("ground drop", _mz)
# the slipper: heel resting on the daruma's body, toe down on the tile beyond it (away from camera)
ux, uy = math.cos(ZR + math.pi), math.sin(ZR + math.pi)          # along its axis, toward its base
# lying across it: heel on the daruma's top, toe on the tile to screen-left, its side to the camera
bpy.context.view_layer.update()
_Mw = dar.matrix_world; _T = max((_Mw @ v.co for v in dar.data.vertices), key=lambda v: v.z)
# the father's navy slipper fell across it and pins it (Bullet: dropped onto the held daruma, baked once)
_sdx, _sdy = [float(v) for v in a.sldrop.split(",")] if a.sldrop else (0.0, 0.0)
sl = Pr.slipper("sl_dad_a", tuple(float(v) for v in a.slcol.split(",")), 27.0, (0.23 + _sdx, 0.54 + _sdy, 0.17), a.slyaw, tilt=(0.25, 0.0), dust=a.sldust, material=a.slmat)
pin = S.Sim(("s19pin" if abs(a.slyaw - 2.6) < 1e-6 else "s19pin_y%.2f" % a.slyaw) + ("_d%+.3f%+.3f" % (_sdx, _sdy) if a.sldrop else "") + ("_zr%d" % round(a.zr) if abs(a.zr + 146) > 0.5 else ""), 60); pin.set_colliders(door=True)
_pd = pin.daruma(dar); pin.items[-1][2]["hold"] = 10 ** 6                # the daruma does not move while the slipper falls
pin.body(sl, mass=0.10, friction=0.8, step=5)
pin_data = pin.run(a.bake)
if a.slrim > 0:
    _slm = [o for o in bpy.data.objects if o.type == "MESH" and o.name.startswith("sl_dad_a")]
    _sr = k3d.light("slipper_rim", (0.40, 0.28, 0.34), (0.23, 0.56, 0.10), a.slrim, kind="AREA", size=(0.20, 0.20), color=(0.80, 0.86, 1.0))
    k3d.link_light(_sr, _slm)
    _sf = k3d.light("slipper_fill", (-0.10, 0.95, 0.30), (0.23, 0.56, 0.10), a.slrim * 0.25, kind="AREA", size=(0.30, 0.30), color=(1.0, 0.85, 0.70))
    k3d.link_light(_sf, _slm)
if a.part in (20, 21):
    # the aftershock: the floor jolts, the daruma is let go; the slipper slides off and it rises in the beam (Bullet)
    for o in (dar, sl):
        if o.animation_data: o.animation_data_clear()
    bpy.context.scene.frame_set(1)
    _rows = {k: v[-1] for k, v in pin_data.items()}
    _shk = lambda f: (0.010 * math.sin(f * 1.7) * math.exp(-max(0, f - 30) / 10.0), 0.007 * math.sin(f * 2.3 + 1) * math.exp(-max(0, f - 30) / 10.0), 0.0) if f >= 28 else (0, 0, 0)
    # place the slipper where it came to rest in shot 19
    import mathutils as _mu
    _sl_row = _rows[sl.name + "_rb"]
    bpy.context.view_layer.update()
    _W = S._pts_world(sl, 5); _c = _W.mean(0)
    _Mp0 = _mu.Matrix.Translation(_c); _Mp1 = _mu.Matrix.Translation(_sl_row[1:4]) @ _mu.Quaternion(_sl_row[4:8]).to_matrix().to_4x4()
    _M = _Mp1 @ _Mp0.inverted() @ sl.matrix_world
    _l, _r, _s_ = _M.decompose(); sl.rotation_mode = "QUATERNION"; sl.location = _l; sl.rotation_quaternion = _r
    after = S.Sim("s20" + ("_fu" if a.faceup else "") + ("_g" if a.ground else "") + ("_sp%d" % round(a.spin) if a.spin and not a.faceup else "") + ("" if abs(a.slyaw - 2.6) < 1e-6 else "_y%.2f" % a.slyaw) + ("_zr%d" % round(a.zr) if abs(a.zr + 146) > 0.5 else "") + ("_ad%.2f" % a.rdamp if abs(a.rdamp - 0.16) > 1e-6 else ""), N); after.set_colliders(door=True, shake=_shk)
    after.daruma(dar, damp=(0.05, a.rdamp)); after.items[-1][2]["hold"] = 30
    if not a.faceup: after.body(sl, mass=0.10, friction=0.8, step=5)   # new cut: the slipper lies where it fell and stays
    after_data = after.run(a.bake)
    if a.part == 21:                                   # hold the last pose of shot 20
        for o in (dar, sl):
            bpy.context.scene.frame_set(N + 1); M = o.matrix_world.copy()
            o.animation_data_clear(); o.matrix_world = M
# plaster that came off the walls: crumbs and grit round the daruma, the beam rakes across them
m_pl = bpy.data.materials.get("plaster2") or bpy.data.materials.get("plaster")
_crc = [(0.62, 0.58, 0.52), (0.48, 0.44, 0.38), (0.70, 0.64, 0.52), (0.30, 0.28, 0.26), (0.55, 0.47, 0.36), (0.66, 0.66, 0.62), (0.40, 0.34, 0.27)]
for k in range(170):
    g = np.random.default_rng(500 + k)
    rr_ = 0.055 + g.exponential(0.07); aa = g.uniform(0, 6.28)
    cx_, cy_ = 0.20 + rr_ * math.cos(aa), 0.56 + rr_ * math.sin(aa) * 0.8
    sz = float(np.clip(0.0005 + g.exponential(0.0009), 0.0005, 0.0040))      # mostly dust and grit, a few real crumbs
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=1 if a.flakes else 2, radius=sz, location=(cx_, cy_, sz * (0.12 if a.flakes else 0.30)))
    cr_ = bpy.context.active_object; cr_.name = "crumb%d" % k
    cut = [g.normal(0, 1, 3) for _ in range(4)]                     # broken faces: a few planes shaved off, the rest lumpy
    for v in cr_.data.vertices:
        p_ = np.array(v.co) / sz; f_ = 1.0 + 0.10 * g.normal()
        for c_ in cut:
            c_ = c_ / np.linalg.norm(c_); d_ = p_ @ c_
            if d_ > 0.55: f_ = min(f_, 0.55 / max(d_, 1e-3))
        v.co *= f_
    cr_.data.polygons.foreach_set("use_smooth", [True] * len(cr_.data.polygons))
    cr_.scale = (1.0, g.uniform(0.6, 1.0), g.uniform(0.15, 0.32) if a.flakes else g.uniform(0.35, 0.7)); cr_.rotation_euler = (g.normal(0, 0.15) if a.flakes else 0, g.normal(0, 0.15) if a.flakes else 0, g.uniform(0, 6.28))
    mc_ = Wd.simple("crumb_m%d" % (k % 21), tuple(np.array(_crc[k % 7]) * ((0.30 + 0.08 * (k % 3)) if a.flakes else (0.55 + 0.12 * (k % 3)))), rough=0.95)
    cr_.data.materials.append(mc_)
Pr.slipper("sl_dad_b", (0.020, 0.028, 0.065), 27.0, (-0.05, 0.98, 0.0), -0.4, dust=0.35)

# dust hanging in the air after the quake, the beam needs it
if a.vol > 0:
    mv = bpy.data.materials.new("haze"); mv.use_nodes = True; nt = mv.node_tree; nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial"); v = nt.nodes.new("ShaderNodeVolumePrincipled")
    nz = nt.nodes.new("ShaderNodeTexNoise"); nz.inputs["Scale"].default_value = 3.0; nz.inputs["Detail"].default_value = 3.0
    mm = nt.nodes.new("ShaderNodeMath"); mm.operation = "MULTIPLY"; mm.inputs[1].default_value = a.vol * 1.6
    nt.links.new(nz.outputs[0], mm.inputs[0]); nt.links.new(mm.outputs[0], v.inputs["Density"])
    v.inputs["Anisotropy"].default_value = 0.55; v.inputs["Color"].default_value = (0.85, 0.82, 0.76, 1)
    nt.links.new(v.outputs[0], out.inputs["Volume"])
    k3d.solid_box("haze", (-0.89, 0.0, 0.0), (0.89, 2.5, 2.39), material=mv)

if a.moon > 0:
    k3d.light("moon_door", (0.30, -0.45, 1.45), (0.20, 0.70, 0.0), a.moon, kind="AREA", size=(1.2, 0.9), color=(0.52, 0.64, 1.0))
# the flashlight: from the step, held at chest height by someone kneeling; searches, then finds it
fl = k3d.light("flashlight", (-0.62, 1.45, 0.85), (0, 0, 0), 160.0, kind="SPOT", cone=15, blend=0.35, radius=0.022,
               color=(1.0, 0.93, 0.80))
# a real torch throws its reflector: a hot core, a dark ring, a bright ring, an uneven spill; not a perfect disc
def torch_pattern(light, tan_half=math.tan(math.radians(7.5))):
    ld = light.data; ld.use_nodes = True; nt = ld.node_tree
    em = next(n for n in nt.nodes if n.type == "EMISSION")
    tc = nt.nodes.new("ShaderNodeTexCoord"); sp = nt.nodes.new("ShaderNodeSeparateXYZ"); nt.links.new(tc.outputs["Normal"], sp.inputs[0])
    M = lambda op, a, b: (lambda n: (n.__setattr__("operation", op), [nt.links.new(x, n.inputs[i]) if not isinstance(x, (int, float)) else n.inputs[i].__setattr__("default_value", x) for i, x in enumerate((a, b))], n.outputs[0])[-1])(nt.nodes.new("ShaderNodeMath"))
    r = M("DIVIDE", M("SQRT", M("ADD", M("MULTIPLY", sp.outputs[0], sp.outputs[0]), M("MULTIPLY", sp.outputs[1], sp.outputs[1])), 0.0), M("MAXIMUM", M("MULTIPLY", sp.outputs[2], -1.0), 1e-4))
    u = M("DIVIDE", r, tan_half)
    rp = nt.nodes.new("ShaderNodeValToRGB"); nt.links.new(u, rp.inputs[0]); el = rp.color_ramp.elements
    pts = [(0.0, 1.30), (0.16, 1.0), (0.30, 0.66), (0.44, 0.96), (0.62, 0.58), (0.84, 0.34), (1.0, 0.18)]
    el[0].position, el[0].color = pts[0][0], (pts[0][1],) * 3 + (1,); el[1].position, el[1].color = pts[-1][0], (pts[-1][1],) * 3 + (1,)
    for p_, v_ in pts[1:-1]:
        e_ = el.new(p_); e_.color = (v_, v_, v_, 1)
    rp.color_ramp.interpolation = "B_SPLINE"
    nz = nt.nodes.new("ShaderNodeTexNoise"); nz.inputs["Scale"].default_value = 40.0; nz.inputs["Detail"].default_value = 3.0
    nt.links.new(tc.outputs["Normal"], nz.inputs["Vector"])
    sv = M("ADD", 0.80, M("MULTIPLY", nz.outputs[0], 0.40))
    s = M("MULTIPLY", rp.outputs[0], sv)
    nt.links.new(s, em.inputs["Strength"])
torch_pattern(fl)

# the beam itself: a clean emissive cone (no volume noise), brightest on its axis and near the lens, faint dust in it
def fake_beam(light, length=1.75, half_deg=7.5, strength=0.55):
    R = length * math.tan(math.radians(half_deg))
    bpy.ops.mesh.primitive_cone_add(vertices=96, radius1=R, radius2=0.004, depth=length, end_fill_type="NOTHING")
    cb = bpy.context.active_object; cb.name = "beam_cone"; bpy.ops.object.shade_smooth()
    cb.parent = light; cb.matrix_parent_inverse.identity(); cb.location = (0, 0, -length / 2); cb.rotation_euler = (0, 0, 0)
    for at_ in ("visible_shadow", "visible_diffuse", "visible_glossy", "visible_transmission", "visible_volume_scatter"):
        setattr(cb, at_, False)
    mb = bpy.data.materials.new("beam"); mb.use_nodes = True; nt_ = mb.node_tree; nt_.nodes.clear()
    o_ = nt_.nodes.new("ShaderNodeOutputMaterial"); ad = nt_.nodes.new("ShaderNodeAddShader")
    tr = nt_.nodes.new("ShaderNodeBsdfTransparent"); em = nt_.nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = (1.0, 0.93, 0.80, 1)
    lw = nt_.nodes.new("ShaderNodeLayerWeight"); lw.inputs["Blend"].default_value = 0.5
    inv = nt_.nodes.new("ShaderNodeMath"); inv.operation = "SUBTRACT"; inv.inputs[0].default_value = 1.0
    nt_.links.new(lw.outputs["Facing"], inv.inputs[1])
    pw = nt_.nodes.new("ShaderNodeMath"); pw.operation = "POWER"; pw.inputs[1].default_value = 3.2; nt_.links.new(inv.outputs[0], pw.inputs[0])
    tc_ = nt_.nodes.new("ShaderNodeTexCoord"); sz_ = nt_.nodes.new("ShaderNodeSeparateXYZ"); nt_.links.new(tc_.outputs["Object"], sz_.inputs[0])
    t_ = nt_.nodes.new("ShaderNodeMapRange"); t_.inputs["From Min"].default_value = length / 2; t_.inputs["From Max"].default_value = -length / 2
    t_.inputs["To Min"].default_value = 1.0; t_.inputs["To Max"].default_value = 0.35; nt_.links.new(sz_.outputs[2], t_.inputs["Value"])
    nz_ = nt_.nodes.new("ShaderNodeTexNoise"); nz_.inputs["Scale"].default_value = 9.0; nz_.inputs["Detail"].default_value = 4.0
    nt_.links.new(tc_.outputs["Object"], nz_.inputs["Vector"])
    nr = nt_.nodes.new("ShaderNodeMapRange"); nr.inputs["To Min"].default_value = 0.55; nr.inputs["To Max"].default_value = 1.25
    nt_.links.new(nz_.outputs[0], nr.inputs["Value"])
    m1 = nt_.nodes.new("ShaderNodeMath"); m1.operation = "MULTIPLY"; nt_.links.new(pw.outputs[0], m1.inputs[0]); nt_.links.new(t_.outputs[0], m1.inputs[1])
    m2 = nt_.nodes.new("ShaderNodeMath"); m2.operation = "MULTIPLY"; nt_.links.new(m1.outputs[0], m2.inputs[0]); nt_.links.new(nr.outputs[0], m2.inputs[1])
    m3 = nt_.nodes.new("ShaderNodeMath"); m3.operation = "MULTIPLY"; m3.inputs[1].default_value = strength; nt_.links.new(m2.outputs[0], m3.inputs[0])
    nt_.links.new(m3.outputs[0], em.inputs["Strength"])
    nt_.links.new(tr.outputs[0], ad.inputs[0]); nt_.links.new(em.outputs[0], ad.inputs[1]); nt_.links.new(ad.outputs[0], o_.inputs["Surface"])
    mb.blend_method = "BLEND" if hasattr(mb, "blend_method") else None
    cb.data.materials.append(mb)
    return cb
if a.beam > 0: fake_beam(fl, strength=a.beam * (0.35 if a.part == 21 else 1.0))

# (a visible torch body + hot lens read as a default Blender sphere in r23: the source stays just out of frame)
if False:
    bpy.ops.mesh.primitive_cylinder_add(vertices=32, radius=0.016, depth=0.11, location=(0, 0, 0.057))
    _tb = bpy.context.active_object; _tb.name = "torch_body"; _tb.parent = fl
    _tb.data.materials.append(Wd.simple("torch_plastic", (0.02, 0.02, 0.022), rough=0.45))
    bpy.ops.mesh.primitive_circle_add(vertices=32, radius=0.0135, fill_type="NGON", location=(0, 0, 0.0005))
    _tl = bpy.context.active_object; _tl.name = "torch_lens"; _tl.parent = fl
    _ml = bpy.data.materials.new("torch_lens"); _ml.use_nodes = True
    _e = _ml.node_tree.nodes.new("ShaderNodeEmission"); _e.inputs["Strength"].default_value = 40.0; _e.inputs["Color"].default_value = (1.0, 0.93, 0.80, 1)
    _ml.node_tree.links.new(_e.outputs[0], next(n for n in _ml.node_tree.nodes if n.type == "OUTPUT_MATERIAL").inputs[0]); _tl.data.materials.append(_ml)
    _tl.rotation_euler = (math.pi, 0, 0)
_RISE = bool(a.rise and a.part in (20, 21))
if _RISE:                                          # where the risen daruma's face ends up looking (frame N of the bake)
    _rv = [float(x) for x in a.rise.split(",")]; _d, _el = _rv[0], _rv[1]; _rang = _rv[2] if len(_rv) > 2 else 0.0
    bpy.context.scene.frame_set(N); bpy.context.view_layer.update()
    _cen = dar.matrix_world.translation.copy(); _fp = bpy.data.objects["daruma_face"].matrix_world.translation.copy()
    _fd = Vector((_fp.x - _cen.x, _fp.y - _cen.y, 0)).normalized()
    _rcz = dar.matrix_world @ Vector((0, 0, 0.055))
    _rtg = _rcz + Vector((-_fd.y, _fd.x, 0)) * a.ohlat + Vector((0, 0, a.aim))
    _fdc = Matrix.Rotation(math.radians(_rang), 3, "Z") @ _fd
    _rp0 = _rcz + _fdc * (_d * math.cos(math.radians(_el))) + Vector((0, 0, _d * math.sin(math.radians(_el))))
    _ra, _rd, _rh = [float(x) for x in a.rtorch.split(",")]
    _fd2 = Matrix.Rotation(math.radians(_ra), 3, "Z") @ _fd
    _rtorch = _rcz + _fd2 * _rd + Vector((0, 0, _rh))      # the torch is held up by the step, beside the camera
    _rtrack = []
    for f in range(1, N + 1):
        bpy.context.scene.frame_set(f); _rtrack.append((dar.matrix_world @ Vector((0, 0, 0.05))).copy())
    bpy.context.scene.frame_set(1)
    _foc = bpy.data.objects.new("focus20", None); bpy.context.scene.collection.objects.link(_foc); _foc.location = _rcz + _fd * 0.045
keys = [(1, (-0.55, 0.45, 0.05)), (40, (-0.40, 0.30, 0.02)), (80, (0.05, 0.30, 0.02)), (115, (0.30, 0.75, 0.02)),
        (140, (0.17, 0.60, 0.02)), (N, (0.16, 0.61, 0.015))]
if a.part == 20: keys = [(1, (0.16, 0.61, 0.015)), (N, (0.19, 0.57, 0.04))]
if a.part == 21:
    bpy.context.view_layer.update()
    _slc = S._pts_world(sl, 9).mean(0)
    keys = [(1, (0.19, 0.57, 0.04)), (30, (0.19, 0.57, 0.04)), (90, tuple(_slc)), (N, tuple(_slc + np.array([0.01, 0.0, 0.0])))]
def at(f):
    for (f0, p0), (f1, p1) in zip(keys, keys[1:]):
        if f0 <= f <= f1:
            u = k3d.ease((f - f0) / (f1 - f0), "inout"); return Vector(p0).lerp(Vector(p1), u)
    return Vector(keys[-1][1])
def hand(t, amp, seed):
    return amp * (math.sin(t * 1.3 + seed) * 0.6 + math.sin(t * 2.9 + 2 * seed) * 0.3 + math.sin(t * 6.1 + 3 * seed) * 0.1)
for f in range(1, N + 1):
    t = (f - 1) / FPS
    pos = Vector(tuple(float(v) for v in a.torch.split(","))) + Vector((hand(t, 0.01, 1), hand(t, 0.01, 2), hand(t, 0.006, 3)))   # torch held on the floor: light rakes the tile
    tg = at(f) + Vector((hand(t, 0.012, 4), hand(t, 0.012, 5), 0))
    if _RISE and a.part == 20: pos = _rtorch + Vector((hand(t, 0.01, 1), hand(t, 0.01, 2), hand(t, 0.006, 3))); tg = _rtrack[f - 1] + Vector((hand(t, 0.006, 4), hand(t, 0.006, 5), 0))
    fl.location = pos; fl.rotation_quaternion = k3d.look_at_quat(pos, tg)
    fl.keyframe_insert("location", frame=f); fl.keyframe_insert("rotation_quaternion", frame=f)

# camera: low on the step edge, over the scattered tile, at the daruma's height; handheld
p0 = Vector(tuple(float(v) for v in a.cam.split(","))); tg = Vector((0.21, 0.56, 0.055 if p0.z < 0.1 else 0.035))
_f = (tg - p0); _f.z = 0; _f.normalize(); tg = tg + Vector((_f.y, -_f.x, 0.0)) * a.aim
if a.overhead:
    _d, _el = [float(x) for x in a.overhead.split(",")]
    bpy.context.view_layer.update(); _Mw2 = dar.matrix_world; _ax = _Mw2.to_3x3() @ Vector((0, 0, 1)); _hd = Vector((_ax.x, _ax.y, 0)).normalized()
    _cen = _Mw2 @ Vector((0, 0, 0.055))
    tg = _cen + _hd * a.aim + Vector((-_hd.y, _hd.x, 0)) * a.ohlat
    p0 = _cen - _hd * (_d * math.cos(math.radians(_el))) + Vector((0, 0, _d * math.sin(math.radians(_el))))
if a.rise and a.part in (20, 21):
    tg, p0 = _rtg, _rp0
p1 = p0 + (tg - p0) * 0.12
cam = k3d.camera(pos=tuple(p0), target=tuple(tg), lens=a.lens, fstop=a.fstop)
cam.data.dof.use_dof = True; cam.data.dof.focus_object = bpy.data.objects["daruma_face"]; cam.data.dof.aperture_fstop = a.fstop
if _RISE: cam.data.dof.focus_object = _foc
if a.part == 21:                                   # rack focus from the face to the father's slipper as the beam finds it
    _fe = bpy.data.objects.new("focus21", None); bpy.context.scene.collection.objects.link(_fe); cam.data.dof.focus_object = _fe
    _fa = bpy.data.objects["daruma_face"].matrix_world.translation.copy()
    for f in range(1, N + 1):
        _fe.location = _fa.lerp(Vector(tuple(_slc)), float(k3d.ease(min(1.0, max(0.0, (f - 40) / 50)), "inout"))); _fe.keyframe_insert("location", frame=f)
for f in range(1, N + 1):
    t = (f - 1) / FPS; u = k3d.ease((f - 1) / (N - 1), "inout")
    pos = p0.lerp(p1, u) + Vector((hand(t * 0.5, 0.002, 6), hand(t * 0.5, 0.002, 7), hand(t * 0.5, 0.0015, 8)))
    tgf = tg
    if a.part == 20 and f >= 28: pos = pos + Vector((0.006 * math.sin(f * 2.1), 0.004 * math.sin(f * 2.9), 0.004 * math.sin(f * 3.7))) * math.exp(-(f - 28) / 12.0)
    if a.part == 21: tgf = tg.lerp(Vector(at(f)) + Vector((0, 0, 0.02)), float(k3d.ease(min(1.0, max(0.0, (f - 30) / 70)), "inout")) * 0.45)
    cam.location = pos; cam.rotation_mode = "QUATERNION"; cam.rotation_quaternion = k3d.look_at_quat(pos, tgf, roll=a.roll + hand(t, 0.006, 9))
    cam.keyframe_insert("location", frame=f); cam.keyframe_insert("rotation_quaternion", frame=f)
S.era_grade("19")
k3d.render(a)
