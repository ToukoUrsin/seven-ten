"""s27_base.py: shot 27 of "7:10". Years later, 7:10 again. The old daruma, faded pink, chipped, one-eyed, has rolled off
the step and stopped tipped back against a big red-striped shoe, its base toward us: the faded red crayon drawing
of a stick dad with a briefcase walking home. Amber porch light from the open door behind camera.

  farm-render s27_base.py --frames 60 --out DIR --pct 50 --spp 16 --include ../lib --include ../tex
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
    p.add_argument("--vol", type=float, default=0.02)
    p.add_argument("--exposure", type=float, default=-0.35)
    p.add_argument("--key", type=float, default=6.0)
    p.add_argument("--solo", default="", help="debug: keep only this light (and no emitters)")
    p.add_argument("--tilt", type=float, default=-124.0, help="degrees the daruma is tipped back")
    p.add_argument("--fstop", type=float, default=2.8)
    p.add_argument("--shoerim", type=float, default=0.6)
    p.add_argument("--lens", type=float, default=50.0)
    p.add_argument("--floorkey", type=int, default=0, help="1: the porch key also finds the floor (contact shadow)")
    p.add_argument("--phshoe", type=float, default=0.0, help=">0: the son's shoe in photographed leather and linen (Poly Haven), grimed by this much")
    p.add_argument("--arc", type=float, default=0.0, help="degrees the camera orbits its target over the shot (parallax)")
    p.add_argument("--spin", type=float, default=80.0, help="degrees the daruma is turned about its axis (face toward the camera side)")
a = k3d.args(extra)
N = 192; FPS = 24
s = k3d.studio(frames=(1, N), exposure=a.exposure, look="punchy", bloom=0.10)
k3d.sky_fill(0.06, (0.10, 0.14, 0.32))

P = Wd.genkan(door_open=1.0)
Wd.exterior()
L = Wd.lights("evening")
Wd.set_clock(P, 1, 7, 10, 30)
# the grown son's shoes: big white sneakers with the red stripe, kicked off on the tile; a child's tiny pair
Pr.sneaker("son_L", 27.5, (0.72, 0.18, 0.0), math.pi / 2 + 0.25, wear=0.5, mud=0.25, side="L")
Pr.sneaker_pair("tiny", 14.0, (-0.20, 0.70, 0.0), -math.pi / 2 + 0.1, wear=0.2)
Pr.slipper_pair("sl_dad", (0.040, 0.045, 0.070), (0.15, 1.33, Wd.STEP_Z), size_cm=27.0, dust=0.35)

dar = Wd.daruma(eye1=1.0, eye2=0.0, fade=0.30, wear=0.15, chip=1.0)
Wd.lying(dar, (0.30, 0.62), (math.radians(a.tilt), 0.0, math.radians(-90)), spin=math.radians(a.spin))
for _n in dar.data.materials[0].node_tree.nodes:      # keep the wish upright for the viewer whatever the spin
    if _n.type == "MAPPING" and abs(_n.inputs["Scale"].default_value[0] - 1 / 0.056) < 1e-3:
        _n.inputs["Rotation"].default_value[2] = -math.radians(a.spin)
        _n.inputs["Location"].default_value = (0.5, 0.5, 0)

if a.vol > 0:
    mv = bpy.data.materials.new("haze"); mv.use_nodes = True; nt = mv.node_tree; nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial"); v = nt.nodes.new("ShaderNodeVolumePrincipled")
    v.inputs["Density"].default_value = a.vol; v.inputs["Anisotropy"].default_value = 0.35
    nt.links.new(v.outputs[0], out.inputs["Volume"])
    k3d.solid_box("haze", (-0.89, -1.5, 0.0), (0.89, 3.1, 2.39), material=mv)
L["house"].data.energy = 0.6; L["house2"].data.energy = 0.0; L["porch"].data.energy = 35.0

def hand(t, amp, seed):
    return amp * (math.sin(t * 0.83 + seed) * 0.6 + math.sin(t * 1.91 + 2 * seed) * 0.3 + math.sin(t * 3.7 + 3 * seed) * 0.1)
bpy.context.view_layer.update()
Mw = dar.matrix_world
base_c = Mw @ Vector((0, 0, 0.004)); nrm = (Mw.to_3x3() @ Vector((0, 0, -1))).normalized()
side = Vector((-nrm.y, nrm.x, 0)).normalized()
tg = base_c + Vector((0, 0, 0.012)) - nrm * 0.03
tg = base_c + Vector((0, 0, 0.006))
# the big red-striped sneaker it rolled into: its side against the daruma's head
nh = Vector((nrm.x, nrm.y, 0)).normalized()
shoe_c = base_c - nh * (0.126 + 0.050)
Pr.sneaker("son_R", 27.5, (shoe_c.x, shoe_c.y, 0.0), math.atan2(nh.y, nh.x) + math.pi / 2 + 0.15, wear=0.85, mud=0.55, side="R")
if a.phshoe > 0:
    _g = 1.0 - 0.18 * a.phshoe
    _ml = Wd.pbr("son_lea_ph", "leather_white", 0.10, tint=(0.95 * _g, 0.93 * _g, 0.88 * _g), rough=(0.38, 0.72), bump=1.2, sat=0.15, val=1.25)
    _mc = Wd.pbr("son_can_ph", "rough_linen", 0.04, tint=(0.90 * _g, 0.88 * _g, 0.83 * _g), rough=(0.75, 0.95), bump=1.5, sat=0.0, val=1.9)
    for _o in [o for o in bpy.data.objects if o.type == "MESH" and o.name.startswith("son_R")]:
        for _i, _s in enumerate(_o.material_slots):
            if _s.material and _s.material.name.startswith("snk_leather"): _o.material_slots[_i].material = _ml
            elif _s.material and _s.material.name.startswith("snk_canvas"): _o.material_slots[_i].material = _mc
SV = 0.20
p0 = base_c + nrm * 0.25 + side * 0.23; p0.z = max(p0.z, 0.03) + 0.055
p1 = base_c + nrm * 0.22 + side * 0.20; p1.z = max(p1.z, 0.03) + 0.048
tg = base_c + Vector((0, 0, -0.004)) - nh * 0.06 + side * 0.03
# a warm key from the open door (the porch lamp's spill, raking) and a low bounce off the tile
kl = k3d.light("door_key", tuple(base_c - side * 0.50 + nrm * 0.14 + Vector((0, 0, 0.10))), tuple(base_c), float(a.key) * 4, kind="SPOT", cone=22, blend=0.25, radius=0.004, color=(1.0, 0.66, 0.38))   # hard porch spill, raking
k3d.link_light(kl, [dar] + ([o for o in bpy.data.objects if o.type == "MESH" and any(s_.material and s_.material.name.startswith("tataki") for s_ in o.material_slots)] if a.floorkey else []))          # the key only finds the daruma (and the floor); the shoe stays in the dark
_rcv = [o for o in bpy.data.objects if o.type == "MESH" and not o.name.startswith("son_R")]
for _lo in [o for o in bpy.data.objects if o.type == "LIGHT" and o.name != "door_key"]:
    k3d.link_light(_lo, _rcv)   # the shoe it hit sits in the dark behind it
# a dim warm rim from the hall behind, only on the son's shoe, so it reads as a shoe and not a blob
sr = k3d.light("shoe_rim", tuple(shoe_c + nh * -0.25 + side * -0.10 + Vector((0, 0, 0.22))), tuple(shoe_c + Vector((0, 0, 0.04))), float(a.key) * a.shoerim, kind="AREA", size=(0.12, 0.12), color=(1.0, 0.72, 0.48))
k3d.link_light(sr, [o for o in bpy.data.objects if o.type == "MESH" and o.name.startswith("son_R")])
bn = k3d.light("tile_bounce", tuple(base_c + nrm * 0.25 + Vector((0, 0, -0.02))), tuple(base_c), 0.3, kind="AREA", size=(0.4, 0.4), color=(1.0, 0.78, 0.55))
cam = k3d.camera(pos=tuple(p0), target=tuple(tg), lens=a.lens, fstop=a.fstop)
cam.data.dof.use_dof = True; cam.data.dof.focus_object = bpy.data.objects["daruma_face"] if __import__("os").environ.get("S27_FOCUS") == "face" else dar
for f in range(1, N + 1):
    t = (f - 1) / FPS; u = k3d.ease((f - 1) / (N - 1), "inout")
    pos = p0.lerp(p1, u)
    if a.arc: pos = tg + Matrix.Rotation(math.radians(a.arc * ((f - 1) / (N - 1) - 0.5)), 3, "Z") @ (pos - tg)
    pos = pos + Vector((hand(t, 0.0015, 1), hand(t, 0.0012, 2), hand(t, 0.0008, 3)))
    cam.location = pos; cam.rotation_mode = "QUATERNION"; cam.rotation_quaternion = k3d.look_at_quat(pos, tg, roll=hand(t, 0.003, 4))
    cam.keyframe_insert("location", frame=f); cam.keyframe_insert("rotation_quaternion", frame=f)
if a.solo:
    for o in bpy.data.objects:
        if o.type == "LIGHT" and o.name != a.solo: o.data.energy = 0.0
    bpy.context.scene.world.node_tree.nodes[0].inputs["Strength"].default_value = 0.0 if a.solo != "world" else 1.0
import shot as S
S.era_grade("27")
k3d.render(a)
