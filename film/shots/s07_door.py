"""s07_door.py: shot 7 of "7:10". 7:10 in the evening. A tall shadow grows on the frosted glass of the front door
(the porch lamp behind him) and the daruma turns from us to the door; the door slides; amber light floods the tile and his long shadow falls across the genkan
and over the daruma; the cabinet takes the jolt of the door and the daruma rocks (okiagari, computed).
People are never seen: an invisible body throws the shadow.

  farm-render s07_door.py --frames 40,100 --out DIR --pct 50 --spp 16 --include ../lib --include ../tex --extra="--view A"
"""
import sys, math, pathlib
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "lib"))
import numpy as np
import k3d, bpy
from mathutils import Vector
import world as Wd
import props as Pr
import okiagari
import daruma_geo as DG

def extra(p):
    p.add_argument("--view", default="A", help="A over the daruma's shoulder to the door | B the daruma's face, door behind camera")
    p.add_argument("--aimx", type=float, default=-0.04)
    p.add_argument("--vol", type=float, default=0.025)
    p.add_argument("--exposure", type=float, default=0.0)
    p.add_argument("--yaw", type=float, default=-0.4, help="daruma yaw on the cabinet (radians)")
    p.add_argument("--lensA", type=float, default=30.0)
    p.add_argument("--aimA", type=float, default=0.0, help="A: shift the aim left (m) so the doll leaves the frame edge")
    p.add_argument("--cabglow", type=float, default=0.0, help="A: kitchen spill on the cabinet top (W)")
    p.add_argument("--fill", type=float, default=0.0, help="A: warm kitchen spill on the daruma's near cheek (W)")
    p.add_argument("--lean", type=float, default=10.0)   # how far it leans toward the door once it has turned (deg)
    p.add_argument("--turn", type=float, default=0.0)    # deg it turns from --yaw toward the door as the shadow comes (0 = it does not act)
    p.add_argument("--kage", type=int, default=0, help="1 = the man is a cut-paper shadow puppet in profile at the glass")
    p.add_argument("--door0", type=int, default=58)
    p.add_argument("--kcam", default="0.15,1.45,1.30,0.30,0.0,1.20,24,5.6,1.45")
    p.add_argument("--py", type=float, default=-0.20, help="kage: the puppet's plane (y), outside the glass")
    p.add_argument("--act", type=int, default=1, help="1 = shot 7 (the father comes home) | 3 = shot 24 (years later, the son comes home)")
a = k3d.args(extra)
N = 144; FPS = 24
s = k3d.studio(frames=(1, N), exposure=a.exposure, look="punchy", bloom=0.10)
k3d.sky_fill(0.06, (0.10, 0.14, 0.32))

P = Wd.genkan()
for _n in bpy.data.materials["cab_wood"].node_tree.nodes:      # the getabako top: oiled, dull; no mirror under the doll
    if _n.type == "MAP_RANGE": _n.inputs[3].default_value, _n.inputs[4].default_value = 0.62, 0.88
    if _n.type == "BSDF_PRINCIPLED": _n.inputs["Coat Weight"].default_value = 0.0
L = Wd.lights("evening")
Wd.exterior()
# the lamp fixture itself (seen through the open door)
glow = Wd.simple("bulb", (1, 1, 1))
gnt = glow.node_tree; gp = next(n for n in gnt.nodes if n.type == "BSDF_PRINCIPLED")
gp.inputs["Emission Color"].default_value = (1.0, 0.60, 0.28, 1); gp.inputs["Emission Strength"].default_value = 18.0
bpy.ops.mesh.primitive_uv_sphere_add(segments=24, ring_count=12, radius=0.055, location=(0.45, -1.42, 2.28))
bulb = bpy.context.active_object; bulb.data.materials.append(glow); bulb.visible_shadow = False
Wd.set_clock(P, 1, 7, 10, 2); Wd.set_clock(P, N, 7, 10, 8)

# props: slippers on the step for the three of them (toes into the house), the mother's shoes on the tile
if a.act == 1:
    Pr.slipper_pair("sl_dad", (0.020, 0.028, 0.065), (0.15, 1.33, Wd.STEP_Z), size_cm=27.0)
    Pr.slipper_pair("sl_mum", (0.36, 0.30, 0.22), (-0.22, 1.33, Wd.STEP_Z), size_cm=24.0)
    Pr.slipper_pair("sl_kid", (0.75, 0.55, 0.08), (-0.52, 1.30, Wd.STEP_Z), size_cm=17.0)
    Pr.pumps_pair("pumps", 23.5, (-0.30, 0.78, 0.0), -math.pi / 2)
else:   # years later: the father's slippers kept at the back of the step; the son's family's slippers in front
    Pr.slipper_pair("sl_dad", (0.020, 0.028, 0.065), (0.62, 1.64, Wd.STEP_Z), yaw=math.pi, size_cm=27.0, dust=0.6)
    Pr.slipper_pair("sl_son", (0.10, 0.12, 0.16), (0.15, 1.33, Wd.STEP_Z), size_cm=27.0)
    Pr.slipper_pair("sl_wife", (0.36, 0.30, 0.22), (-0.22, 1.33, Wd.STEP_Z), size_cm=24.0)
    Pr.slipper_pair("sl_tiny", (0.85, 0.45, 0.50), (-0.52, 1.30, Wd.STEP_Z), size_cm=14.0)
    Pr.pumps_pair("pumps", 23.5, (-0.30, 0.78, 0.0), -math.pi / 2)
    Pr.sneaker_pair("tiny", 14.0, (-0.05, 0.62, 0.0), -math.pi / 2 + 0.1, wear=0.2)

# the daruma on the cabinet, facing the door; one eye painted
D = okiagari.Daruma(R=DG.R_ROCK, d=DG.R_ROCK - (DG.R - DG.D_COM))
dar = Wd.daruma(eye1=1.0, eye2=0.0, fade=0.0, wear=0.05) if a.act == 1 else Wd.daruma(eye1=1.0, eye2=0.0, fade=0.30, wear=0.15, chip=1.0)
DOOR0, DOOR1 = a.door0, a.door0 + 24                                   # door slides open
if a.turn:         # it looks at us, then as the shadow grows on the glass it turns to the door and leans toward it; the door's jolt
    import shot as S
    if a.kage == 2:  # the evening nobody comes: it turns to the dark glass and strains toward it, twice
        S.perform(dar, N, beats=[(1.7, 2.6, a.lean, 0.35), (3.0, 4.2, a.lean * 1.25, 0.35)], turns=[(0.3, 1.4, a.turn)], base=Wd.DARUMA_HOME, yaw=a.yaw)
    else:
        S.perform(dar, N, beats=[((DOOR0 + 6) / FPS, (DOOR1 - 4) / FPS, a.lean, 0.6)], turns=[((DOOR0 - 26) / FPS, (DOOR0 + 2) / FPS, a.turn)],
                  kicks=[((DOOR1 - 1) / FPS, -1.6), ((DOOR1 + 30) / FPS, 0.5)], base=Wd.DARUMA_HOME, yaw=a.yaw)
else:
    track = D.simulate(0.0, 0.0, (N - 1) / FPS, fps=FPS, kicks=[((DOOR1 - 1) / FPS, 1.6), ((DOOR1 + 30) / FPS, -0.5)])
    poses = okiagari.pose(D, track, phi0=math.pi / 2, yaw_rate=0.0, yaw_amp=0.05, base=(0.0, 0.0))
    Wd.place_daruma(dar, poses, start=1, base=Wd.DARUMA_HOME, yaw=a.yaw)   # A: 3/4 toward the door, B: face to the glass

# the door
door = P["door"]
for f in range(1, N + 1):
    u = k3d.ease(np.clip((f - DOOR0) / (DOOR1 - DOOR0), 0, 1), "inout")
    door.location.x = -0.86 * u; door.keyframe_insert("location", frame=f)

# him: an invisible body walking up the path to the door, then one step in onto the tile
if a.kage == 2:      # 7:10 and nobody comes: the glass stays empty, the door shut
    s.render.use_motion_blur = False
elif a.kage:
    import kage as K, kage_scenes as KS
    s.render.use_motion_blur = False
    for nm, ac in KS.door(N, DOOR0, who="son" if a.act == 3 else "father").items():
        rig = K.build(ac["parts"], nm, (ac["origin"][0], a.py, 0.0), face=ac["face"], scale=ac["scale"])
        K.perform(rig, ac["keys"], 1, N, step=2)
else:
    man, limbs = Wd.mannequin("father", 1.78)
    t_arrive = Wd.walk_keys(man, limbs, [(0.25, -3.0), (0.42, -0.50)], start=-30, speed=1.05)
    Wd.walk_keys(man, limbs, [(0.42, -0.50), (0.52, 0.40)], start=max(DOOR1 + 2, t_arrive + 4), speed=0.75)

# a thin haze in the genkan so the amber light has a body
if a.vol > 0:
    mv = bpy.data.materials.new("haze"); mv.use_nodes = True; nt = mv.node_tree; nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial"); v = nt.nodes.new("ShaderNodeVolumePrincipled")
    v.inputs["Density"].default_value = a.vol; v.inputs["Anisotropy"].default_value = 0.35
    nt.links.new(v.outputs[0], out.inputs["Volume"])
    k3d.solid_box("haze", (-0.89, -1.5, 0.0), (0.89, 3.1, 2.39), material=mv)
L["porch"].data.energy = 520.0
L["house"].data.energy = 10.0 if a.view == "A" else 28.0   # B: the hall glow lifts the room so the slash lands on a place
# the glow of the glass behind the daruma, as a rim (linked to the daruma only)
rim = k3d.light("glass_rim", (0.62, 0.30, 1.12), (0.66, 0.80, 1.0), 25.0, kind="AREA", size=(0.25, 0.35), color=(1.0, 0.70, 0.45))
if a.view != "A": rim.data.energy = 0.0
else: k3d.link_light(rim, [dar])
if a.view == "A" and a.fill > 0:
    fill = k3d.light("kitchen_spill", (0.22, 1.30, 1.12), (0.66, 0.80, 1.00), a.fill, kind="AREA", size=(0.35, 0.35), color=(1.0, 0.62, 0.36))
    k3d.link_light(fill, [dar])
if a.view == "A" and a.cabglow > 0:
    k3d.light("cab_spill", (0.10, 1.10, 1.40), (0.62, 0.75, 0.92), a.cabglow, kind="AREA", size=(0.8, 0.5), color=(1.0, 0.60, 0.34))

# camera: never locked; a breathing handheld drift and a slow push
def hand(t, amp, seed):
    return amp * (math.sin(t * 0.83 + seed) * 0.6 + math.sin(t * 1.91 + 2 * seed) * 0.3 + math.sin(t * 3.7 + 3 * seed) * 0.1)
if a.view == "K":     # kage: wide from the step, the whole door glass in focus, the daruma small on the getabako at right
    kc = [float(v) for v in a.kcam.split(",")]
    p0 = Vector(kc[0:3]); p1 = p0 + Vector((0.02, -0.08, 0.0)); tg = Vector(kc[3:6]); lens = kc[6]; fst = kc[7]
    focus_o = None
elif a.view == "A":
    p0, p1 = Vector((0.50, 1.32, 1.065)), Vector((0.51, 1.24, 1.055)); tg = Vector((0.58, -0.20, 0.93)); lens = a.lensA; fst = 2.8
    _f = (tg - p0); _f.z = 0; _f.normalize(); tg = tg + Vector((_f.y, -_f.x, 0.0)) * a.aimA
    focus_o = bpy.data.objects["daruma_face"]
else:
    p0, p1 = Vector((0.47, 0.16, 1.00)), Vector((0.49, 0.24, 1.003)); tg = Vector((0.66, 0.80, 1.01)); lens = 55; fst = 2.0
    _f = (tg - p0); _f.z = 0; _f.normalize(); tg = tg - Vector((_f.y, -_f.x, 0.0)) * a.aimx   # aim left of the doll: it sits on the right third
    focus_o = bpy.data.objects["daruma_face"]
cam = k3d.camera(pos=tuple(p0), target=tuple(tg), lens=lens, fstop=fst)
cam.data.dof.use_dof = True; cam.data.dof.aperture_fstop = fst
if focus_o is not None: cam.data.dof.focus_object = focus_o
else: cam.data.dof.focus_distance = kc[8]
for f in range(1, N + 1):
    t = (f - 1) / FPS; u = k3d.ease((f - 1) / (N - 1), "inout")
    pos = p0.lerp(p1, u) + Vector((hand(t, 0.003, 1), hand(t, 0.002, 2), hand(t, 0.002, 3)))
    cam.location = pos; cam.rotation_mode = "QUATERNION"
    cam.rotation_quaternion = k3d.look_at_quat(pos, tg, roll=hand(t, 0.004, 4))
    cam.keyframe_insert("location", frame=f); cam.keyframe_insert("rotation_quaternion", frame=f)
import shot as S
S.era_grade("07" if a.act == 1 else "24")
k3d.render(a)
