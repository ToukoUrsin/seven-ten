"""world.py: the one world of the film "7:10": a genkan (entryway) of a Japanese family house, its shoe cabinet,
the daruma, the family's shoes and slippers, the lights of each era, and the people as shadows only.

Coordinates (metres): the tile floor (tataki) is z = 0, x from -0.90 to 0.90; the sliding front door is the plane
y = 0 (outside is y < 0); the step (agari-kamachi) front edge is y = 1.10, its top z = 0.21; the house floor runs on to
y = 3.2. The shoe cabinet (getabako) stands against the right wall (x = 0.90), top at z = 0.95. The daruma sits on it
near the front edge facing the door (-Y).

Every animated value is keyed from Python (deterministic, farm-safe). The daruma's motion comes from okiagari.py and
baked rigid-body tracks (sim/*.json); nothing on it is keyed by hand.
"""
import math, sys, json, pathlib
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent
FILM = HERE.parent
sys.path.insert(0, str(HERE))
import bpy
from mathutils import Vector, Matrix, Quaternion, Euler
import k3d
import daruma_geo as DG

TEX = FILM / "tex"
CAB_TOP = 0.95
STEP_Y, STEP_Z = 1.10, 0.21
DARUMA_HOME = (0.66, 0.80, CAB_TOP)


# ============================================================================ material helpers
def mat(name):
    m = bpy.data.materials.new(name); m.use_nodes = True
    nt = m.node_tree; nt.nodes.clear()
    return m, nt


def node(nt, typ, **kw):
    n = nt.nodes.new(typ)
    for k, v in kw.items():
        if k in n.inputs: n.inputs[k].default_value = v
        else: setattr(n, k, v)
    return n


def link(nt, a, b):
    nt.links.new(a, b)


def principled(nt):
    out = node(nt, "ShaderNodeOutputMaterial"); p = node(nt, "ShaderNodeBsdfPrincipled")
    link(nt, p.outputs[0], out.inputs[0]); return p, out


def img(path, noncolor=False):
    im = bpy.data.images.load(str(path), check_existing=True)
    if noncolor: im.colorspace_settings.name = "Non-Color"
    return im


def tex_node(nt, path, noncolor=False, interp="Cubic", vec=None, ext="REPEAT"):
    t = node(nt, "ShaderNodeTexImage"); t.image = img(path, noncolor); t.interpolation = interp; t.extension = ext
    if vec is not None: link(nt, vec, t.inputs["Vector"])
    return t


def value(nt, name, v):
    n = node(nt, "ShaderNodeValue"); n.name = name; n.label = name; n.outputs[0].default_value = v
    return n


def math_node(nt, op, a=None, b=None, clamp=False):
    n = node(nt, "ShaderNodeMath", operation=op); n.use_clamp = clamp
    for i, x in enumerate((a, b)):
        if x is None: continue
        if isinstance(x, (int, float)): n.inputs[i].default_value = x
        else: link(nt, x, n.inputs[i])
    return n.outputs[0]


def mix_rgb(nt, fac, a, b, blend="MIX"):
    n = node(nt, "ShaderNodeMix", data_type="RGBA", blend_type=blend)
    for sock, x in ((0, fac), (6, a), (7, b)):
        if isinstance(x, (int, float)): n.inputs[sock].default_value = x
        elif isinstance(x, tuple): n.inputs[sock].default_value = x
        else: link(nt, x, n.inputs[sock])
    return n.outputs[2]


def simple(name, color, rough=0.5, metal=0.0, coat=0.0, sheen=0.0, spec=0.5):
    m, nt = mat(name); p, _ = principled(nt)
    p.inputs["Base Color"].default_value = (*color, 1); p.inputs["Roughness"].default_value = rough
    p.inputs["Metallic"].default_value = metal; p.inputs["Coat Weight"].default_value = coat
    p.inputs["Sheen Weight"].default_value = sheen
    try: p.inputs["Specular IOR Level"].default_value = spec
    except KeyError: pass
    return m


def keyval(obj_or_mat, node_name, frames_values):
    """key a Value node of a material over frames: [(frame, value), ...]."""
    m = obj_or_mat if isinstance(obj_or_mat, bpy.types.Material) else obj_or_mat.active_material
    n = m.node_tree.nodes[node_name]
    for f, v in frames_values:
        n.outputs[0].default_value = v; n.outputs[0].keyframe_insert("default_value", frame=f)


def setval(m, node_name, v):
    m.node_tree.nodes[node_name].outputs[0].default_value = v


# ============================================================================ the daruma
def daruma(name="daruma", eye1=1.0, eye2=0.0, fade=0.0, wear=0.0, chip=0.0, drawing=1, scale=1.0, lumps_seed=0):
    """The hero. eye1/eye2: ink radius of each pupil, 0 = blank white, 1 = fully painted (animatable: the Value nodes
    'eye1', 'eye2'). fade: sun-fade 0..1. wear: paint rubbed to paper 0..1. chip: the quake chip 0/1.
    drawing: 1 = the boy's crayon wish on the base, 2 = the daughter's, 0 = none."""
    V, F, UV = DG.grid()
    o = k3d.mesh_object(name, V, F, smooth_angle=180)
    me = o.data; uvl = me.uv_layers.new(name="UVMap")
    li = np.zeros(len(me.loops), np.int32); me.loops.foreach_get("vertex_index", li)
    uvl.data.foreach_set("uv", UV[li].astype(np.float32).ravel())
    m, nt = mat(name + "_paint"); p, out = principled(nt)
    uv = node(nt, "ShaderNodeUVMap").outputs[0]
    col = tex_node(nt, TEX / "daruma_col.png", vec=uv)
    gold = tex_node(nt, TEX / "daruma_gold.png", noncolor=True, vec=uv)
    wearT = tex_node(nt, TEX / "daruma_wear.png", noncolor=True, vec=uv)
    e1 = tex_node(nt, TEX / "daruma_eye1.png", noncolor=True, vec=uv)
    e2 = tex_node(nt, TEX / "daruma_eye2.png", noncolor=True, vec=uv)
    sep = node(nt, "ShaderNodeSeparateColor"); link(nt, wearT.outputs["Color"], sep.inputs[0])
    rub, chipm, facem = sep.outputs[0], sep.outputs[1], sep.outputs[2]
    vE1 = value(nt, "eye1", eye1); vE2 = value(nt, "eye2", eye2)
    vFade = value(nt, "fade", fade); vWear = value(nt, "wear", wear); vChip = value(nt, "chip", chip)
    # sun fade: lighter, pinker, less saturated red; the gofun yellows a little
    hsv = node(nt, "ShaderNodeHueSaturation"); hsv.inputs["Hue"].default_value = 0.508
    hsv.inputs["Saturation"].default_value = 0.80; hsv.inputs["Value"].default_value = 1.10
    link(nt, col.outputs["Color"], hsv.inputs["Color"])
    c = mix_rgb(nt, vFade.outputs[0], col.outputs["Color"], hsv.outputs[0])
    # hand-laid lacquer is never one flat red: slow mottling where the coat went on thicker or thinner
    tcm_ = node(nt, "ShaderNodeTexCoord"); nlm = node(nt, "ShaderNodeTexNoise", Scale=35.0, Detail=5.0, Roughness=0.6)
    link(nt, tcm_.outputs["Object"], nlm.inputs["Vector"])
    lmv = node(nt, "ShaderNodeMapRange"); link(nt, nlm.outputs[0], lmv.inputs[0])
    lmv.inputs[1].default_value, lmv.inputs[2].default_value = 0.3, 0.7; lmv.inputs[3].default_value, lmv.inputs[4].default_value = 0.86, 1.10
    _cv = node(nt, "ShaderNodeCombineColor"); [link(nt, lmv.outputs[0], _cv.inputs[i]) for i in range(3)]
    c = mix_rgb(nt, 1.0, c, _cv.outputs[0], blend="MULTIPLY")
    # ink of the eyes: pupil radius 0.37 of the (2 ER) distance field when fully painted
    def ink_of(et, v):
        r = math_node(nt, "MULTIPLY", v.outputs[0], 0.37)
        edge = math_node(nt, "SUBTRACT", r, et.outputs["Color"])           # > 0 inside the ink
        return math_node(nt, "MULTIPLY", math_node(nt, "MULTIPLY", edge, 120.0), 1.0, clamp=True)
    ink1 = ink_of(e1, vE1); ink2 = ink_of(e2, vE2)
    inkm = math_node(nt, "MAXIMUM", ink1, ink2)
    # sumi is not a flat black: dry-brush streaks show a warm grey where the brush ran out, denser where it pooled
    tci_ = node(nt, "ShaderNodeTexCoord"); mpi_ = node(nt, "ShaderNodeMapping"); mpi_.inputs["Scale"].default_value = (260.0, 260.0, 1400.0)
    link(nt, tci_.outputs["Object"], mpi_.inputs["Vector"])
    ni_ = node(nt, "ShaderNodeTexNoise", Scale=1.0, Detail=6.0, Roughness=0.7); link(nt, mpi_.outputs[0], ni_.inputs["Vector"])
    nif = node(nt, "ShaderNodeMapRange"); link(nt, ni_.outputs[0], nif.inputs[0])
    nif.inputs[1].default_value, nif.inputs[2].default_value = 0.64, 0.82; nif.inputs[3].default_value, nif.inputs[4].default_value = 0.0, 1.0
    inkc = mix_rgb(nt, nif.outputs[0], (0.010, 0.009, 0.009, 1), (0.085, 0.075, 0.066, 1))
    c = mix_rgb(nt, inkm, c, inkc)
    # wear: rub map above (1 - wear) shows the paper under the paint
    thr = math_node(nt, "SUBTRACT", 1.0, vWear.outputs[0])
    paper_show = math_node(nt, "MULTIPLY", math_node(nt, "SUBTRACT", rub, thr), 14.0, clamp=True)
    chip_show = math_node(nt, "MULTIPLY", chipm, vChip.outputs[0])
    raw = math_node(nt, "MAXIMUM", paper_show, chip_show)
    c = mix_rgb(nt, raw, c, (0.66, 0.58, 0.45, 1))
    # the base is bare pressed paper, not the UV texture (its pole row smears into radial streaks): object-space fibre
    tcb_ = node(nt, "ShaderNodeTexCoord"); szb_ = node(nt, "ShaderNodeSeparateXYZ"); link(nt, tcb_.outputs["Object"], szb_.inputs[0])
    bmask = node(nt, "ShaderNodeMapRange"); link(nt, szb_.outputs[2], bmask.inputs[0])
    bmask.inputs[1].default_value, bmask.inputs[2].default_value = 0.0062, 0.0090; bmask.inputs[3].default_value, bmask.inputs[4].default_value = 1.0, 0.0
    npb = node(nt, "ShaderNodeTexNoise", Scale=90.0, Detail=9.0, Roughness=0.68); link(nt, tcb_.outputs["Object"], npb.inputs["Vector"])
    pap = mix_rgb(nt, npb.outputs[0], (0.70, 0.63, 0.50, 1), (0.84, 0.78, 0.66, 1))
    c = mix_rgb(nt, bmask.outputs[0], c, pap)
    # the wish on the base, projected along Z in object space
    if drawing:
        tc = node(nt, "ShaderNodeTexCoord")
        mp = node(nt, "ShaderNodeMapping"); mp.inputs["Scale"].default_value = (1 / 0.056, -1 / 0.056, 1)
        mp.inputs["Location"].default_value = (0.5, 0.5, 0)
        link(nt, tc.outputs["Object"], mp.inputs["Vector"])
        dt = tex_node(nt, TEX / ("base_drawing.png" if drawing == 1 else "base_drawing2.png"), vec=mp.outputs[0], ext="CLIP")
        sepz = node(nt, "ShaderNodeSeparateXYZ"); link(nt, tc.outputs["Object"], sepz.inputs[0])
        low = math_node(nt, "LESS_THAN", sepz.outputs[2], 0.0095)
        vDraw = value(nt, "drawing", 1.0)
        a_ = math_node(nt, "MULTIPLY", math_node(nt, "MULTIPLY", dt.outputs["Alpha"], low), vDraw.outputs[0])
        # the crayon's wipe: texture u left of "drawx" is drawn (shot 3 keys it with the crayon tip; default all drawn)
        vX = value(nt, "drawx", 2.0)
        sepu = node(nt, "ShaderNodeSeparateXYZ"); link(nt, mp.outputs[0], sepu.inputs[0])
        wipe = math_node(nt, "MULTIPLY", math_node(nt, "SUBTRACT", vX.outputs[0], sepu.outputs[0]), 60.0, clamp=True)
        a_ = math_node(nt, "MULTIPLY", a_, wipe)
        # wax crayon skips the valleys of the paper: the line is broken by the paper's tooth, denser where pressed
        ncr = node(nt, "ShaderNodeTexNoise", Scale=2200.0, Detail=3.0, Roughness=0.6); link(nt, tc.outputs["Object"], ncr.inputs["Vector"])
        ncm = node(nt, "ShaderNodeMapRange"); link(nt, ncr.outputs[0], ncm.inputs[0])
        ncm.inputs[1].default_value, ncm.inputs[2].default_value = 0.36, 0.56; ncm.inputs[3].default_value, ncm.inputs[4].default_value = 0.50, 1.0      # pressed hard: it must read at a glance
        a_ = math_node(nt, "MULTIPLY", a_, ncm.outputs[0])
        a_ = math_node(nt, "MULTIPLY", a_, math_node(nt, "SUBTRACT", 1.0, math_node(nt, "MULTIPLY", vFade.outputs[0], 0.25)))
        c = mix_rgb(nt, a_, c, dt.outputs["Color"])
    # hand-made, handled: gofun shows paper fibre and a warm mottle; grime settles in the crevices; gold leaf is laid in
    # squares that crack, so the red shows through hairlines and the metal is uneven
    tcg_ = node(nt, "ShaderNodeTexCoord")
    nfib = node(nt, "ShaderNodeTexNoise", Scale=2600.0, Detail=4.0, Roughness=0.75); link(nt, tcg_.outputs["Object"], nfib.inputs["Vector"])
    nmot = node(nt, "ShaderNodeTexNoise", Scale=60.0, Detail=4.0, Roughness=0.6); link(nt, tcg_.outputs["Object"], nmot.inputs["Vector"])
    fibm = math_node(nt, "ADD", 0.90, math_node(nt, "MULTIPLY", nfib.outputs[0], 0.14))
    face_tex = mix_rgb(nt, math_node(nt, "MULTIPLY", nmot.outputs[0], 0.15), c, (0.80, 0.70, 0.52, 1))
    face_tex = mix_rgb(nt, 1.0, face_tex, fibm, blend="MULTIPLY")
    c = mix_rgb(nt, math_node(nt, "MULTIPLY", facem, math_node(nt, "SUBTRACT", 1.0, inkm)), c, face_tex)
    aon = node(nt, "ShaderNodeAmbientOcclusion"); aon.inputs["Distance"].default_value = 0.006; aon.samples = 8
    grime = math_node(nt, "MULTIPLY", math_node(nt, "SUBTRACT", 1.0, aon.outputs["AO"]), 0.55)
    c = mix_rgb(nt, grime, c, (0.10, 0.06, 0.04, 1), blend="MULTIPLY")
    vcr = node(nt, "ShaderNodeTexVoronoi", feature="DISTANCE_TO_EDGE"); vcr.inputs["Scale"].default_value = 260.0
    link(nt, tcg_.outputs["Object"], vcr.inputs["Vector"])
    crack = node(nt, "ShaderNodeMapRange"); link(nt, vcr.outputs["Distance"], crack.inputs[0])
    crack.inputs[1].default_value, crack.inputs[2].default_value = 0.0, 0.035; crack.inputs[3].default_value, crack.inputs[4].default_value = 1.0, 0.0
    leafv = math_node(nt, "ADD", 0.88, math_node(nt, "MULTIPLY", nmot.outputs[0], 0.18))
    goldm = math_node(nt, "MULTIPLY", gold.outputs["Color"], math_node(nt, "SUBTRACT", 1.0, math_node(nt, "MULTIPLY", crack.outputs[0], 0.3)))
    c = mix_rgb(nt, math_node(nt, "MULTIPLY", math_node(nt, "MULTIPLY", gold.outputs["Color"], crack.outputs[0]), 0.30), c, (0.30, 0.035, 0.025, 1))
    link(nt, c, p.inputs["Base Color"])
    # gold leaf: metallic, a little rough; paper and face matte; red lacquer with a clear coat
    gm = math_node(nt, "MULTIPLY", math_node(nt, "MULTIPLY", goldm, leafv), math_node(nt, "SUBTRACT", 1.0, raw))
    link(nt, gm, p.inputs["Metallic"])
    rough = math_node(nt, "ADD", math_node(nt, "MULTIPLY", facem, 0.22), 0.52)
    rough = math_node(nt, "ADD", rough, math_node(nt, "MULTIPLY", raw, 0.45))
    rough = math_node(nt, "ADD", rough, math_node(nt, "MULTIPLY", gm, 0.06))          # gold leaf: soft, no hot spot
    link(nt, rough, p.inputs["Roughness"])
    coat = math_node(nt, "MULTIPLY", math_node(nt, "SUBTRACT", 1.0, math_node(nt, "MAXIMUM", facem, raw)), 0.06)
    coat = math_node(nt, "MULTIPLY", coat, math_node(nt, "SUBTRACT", 1.0, math_node(nt, "MULTIPLY", vFade.outputs[0], 0.6)))
    link(nt, coat, p.inputs["Coat Weight"]); p.inputs["Coat Roughness"].default_value = 0.24
    # papier-mache surface: low lumps, paper fibre, vertical brush streaks in the lacquer, paint relief (gofun face,
    # sumi ink and gold leaf stand a little proud of the red); the chip is a dent with torn edges
    tco = node(nt, "ShaderNodeTexCoord")
    n1 = node(nt, "ShaderNodeTexNoise", Scale=140.0, Detail=6.0, Roughness=0.62)
    n2 = node(nt, "ShaderNodeTexNoise", Scale=1700.0, Detail=2.0)
    stm = node(nt, "ShaderNodeMapping"); stm.inputs["Scale"].default_value = (900.0, 900.0, 60.0)
    link(nt, tco.outputs["Object"], stm.inputs["Vector"])
    n3 = node(nt, "ShaderNodeTexNoise", Scale=1.0, Detail=3.0); link(nt, stm.outputs[0], n3.inputs["Vector"])
    link(nt, tco.outputs["Object"], n1.inputs["Vector"]); link(nt, tco.outputs["Object"], n2.inputs["Vector"])
    hsvc = node(nt, "ShaderNodeSeparateColor", mode="HSV"); link(nt, col.outputs["Color"], hsvc.inputs[0])
    inkr = math_node(nt, "LESS_THAN", hsvc.outputs[2], 0.10)
    relief = math_node(nt, "ADD", math_node(nt, "MULTIPLY", facem, 0.45), math_node(nt, "MULTIPLY", gold.outputs["Color"], 0.8))
    relief = math_node(nt, "ADD", relief, math_node(nt, "MULTIPLY", math_node(nt, "MAXIMUM", inkr, inkm), 0.25))   # sumi stands proud: brush ridges catch light
    h = math_node(nt, "ADD", n1.outputs[0], math_node(nt, "MULTIPLY", n2.outputs[0], 0.15))
    h = math_node(nt, "ADD", h, math_node(nt, "MULTIPLY", n3.outputs[0], 0.6))
    n0 = node(nt, "ShaderNodeTexNoise", Scale=22.0, Detail=3.0, Roughness=0.5)     # hand-laid lacquer: slow undulation
    link(nt, tco.outputs["Object"], n0.inputs["Vector"])
    h = math_node(nt, "ADD", h, math_node(nt, "MULTIPLY", n0.outputs[0], 4.0))
    nh_ = node(nt, "ShaderNodeTexNoise", Scale=170.0, Detail=2.0, Roughness=0.45)   # hand-pressed paper under the lacquer: 5 mm dimples
    link(nt, tco.outputs["Object"], nh_.inputs["Vector"])
    h = math_node(nt, "ADD", h, math_node(nt, "MULTIPLY", nh_.outputs[0], 2.2))
    h = math_node(nt, "MULTIPLY", h, math_node(nt, "SUBTRACT", 1.0, math_node(nt, "MULTIPLY", facem, 0.80)))   # the gofun face is smooth (lacquer streaks on it read as smear in r37)
    sz_ = node(nt, "ShaderNodeSeparateXYZ"); link(nt, tco.outputs["Object"], sz_.inputs[0])
    basem = node(nt, "ShaderNodeMapRange"); link(nt, sz_.outputs[2], basem.inputs[0])
    basem.inputs[1].default_value, basem.inputs[2].default_value = 0.008, 0.016; basem.inputs[3].default_value, basem.inputs[4].default_value = 0.15, 1.0
    h = math_node(nt, "MULTIPLY", h, basem.outputs[0])                  # the base is not lacquered: no orange peel
    npap = node(nt, "ShaderNodeTexNoise", Scale=380.0, Detail=8.0, Roughness=0.7); link(nt, tco.outputs["Object"], npap.inputs["Vector"])
    h = math_node(nt, "ADD", h, math_node(nt, "MULTIPLY", npap.outputs[0], math_node(nt, "MULTIPLY", math_node(nt, "SUBTRACT", 1.0, basem.outputs[0]), 1.8)))   # paper tooth on the base
    nb_ = node(nt, "ShaderNodeMapRange"); link(nt, sz_.outputs[2], nb_.inputs[0])
    nb_.inputs[1].default_value, nb_.inputs[2].default_value = 0.0062, 0.0090      # 0 on the bare paper base, 1 on the lacquer
    coat = math_node(nt, "MULTIPLY", coat, nb_.outputs[0]); link(nt, coat, p.inputs["Coat Weight"])
    rough = math_node(nt, "ADD", rough, math_node(nt, "MULTIPLY", math_node(nt, "SUBTRACT", 1.0, nb_.outputs[0]), 0.38))   # paper is matte
    rough = math_node(nt, "ADD", rough, math_node(nt, "MULTIPLY", math_node(nt, "SUBTRACT", n0.outputs[0], 0.5), 0.30))
    h = math_node(nt, "ADD", h, math_node(nt, "MULTIPLY", relief, 3.0))
    h = math_node(nt, "SUBTRACT", h, math_node(nt, "MULTIPLY", chip_show, 2.0))
    bp = node(nt, "ShaderNodeBump"); bp.inputs["Strength"].default_value = 0.30; bp.inputs["Distance"].default_value = 0.0003
    # streaks also break up the gloss
    rough = math_node(nt, "ADD", rough, math_node(nt, "MULTIPLY", math_node(nt, "SUBTRACT", n3.outputs[0], 0.5), 0.22))
    # sumi ink dries with a soft sheen over the chalky gofun: the strokes catch the light the face does not
    inkg = math_node(nt, "MAXIMUM", inkr, inkm)
    rough = math_node(nt, "SUBTRACT", rough, math_node(nt, "MULTIPLY", inkg, 0.12))   # a faint sheen only: glossy ridges read as chrome streaks (r45)
    # handling: fine scuffs in the lacquer (long thin streaks), so highlights break into a used surface
    scm = node(nt, "ShaderNodeMapping"); scm.inputs["Scale"].default_value = (2400.0, 90.0, 2400.0); scm.inputs["Rotation"].default_value = (0.3, 0.5, 0.9)
    link(nt, tcg_.outputs["Object"], scm.inputs["Vector"])
    nsc = node(nt, "ShaderNodeTexNoise", Scale=1.0, Detail=2.0); link(nt, scm.outputs[0], nsc.inputs["Vector"])
    scr = node(nt, "ShaderNodeMapRange"); link(nt, nsc.outputs[0], scr.inputs[0])
    scr.inputs[1].default_value, scr.inputs[2].default_value = 0.62, 0.75; scr.inputs[3].default_value, scr.inputs[4].default_value = 0.0, 0.0      # (anisotropic scuffs read as brushed metal in r37: off)
    rough = math_node(nt, "ADD", rough, scr.outputs[0])
    p.inputs["Coat Roughness"].default_value = 0.24
    link(nt, math_node(nt, "ADD", 0.30, math_node(nt, "MULTIPLY", scr.outputs[0], 1.2)), p.inputs["Coat Roughness"])   # satin, not a clear-coat hot spot (r47)
    link(nt, rough, p.inputs["Roughness"])
    link(nt, h, bp.inputs["Height"]); link(nt, bp.outputs[0], p.inputs["Normal"])
    # the clear lacquer has its own surface: orange peel and slow hand-laid undulation, so reflections break up
    nop = node(nt, "ShaderNodeTexNoise", Scale=420.0, Detail=2.0); link(nt, tco.outputs["Object"], nop.inputs["Vector"])
    hc = math_node(nt, "ADD", math_node(nt, "MULTIPLY", nop.outputs[0], 0.5), math_node(nt, "MULTIPLY", n0.outputs[0], 3.0))
    hc = math_node(nt, "ADD", hc, math_node(nt, "MULTIPLY", relief, 2.0))
    hc = math_node(nt, "ADD", hc, math_node(nt, "MULTIPLY", nh_.outputs[0], 0.9))     # the lacquer follows the paper's dimples
    bpc = node(nt, "ShaderNodeBump"); bpc.inputs["Strength"].default_value = 0.25; bpc.inputs["Distance"].default_value = 0.0003
    link(nt, hc, bpc.inputs["Height"]); link(nt, bpc.outputs[0], p.inputs["Coat Normal"])
    o.data.materials.append(m)
    # deepen the red toward crimson (AgX pushes saturated red to orange): a gamma on the paint colour
    gm = node(nt, "ShaderNodeGamma"); gm.inputs[1].default_value = 1.6
    for l in [l for l in nt.links if l.from_node == col and l.from_socket.name == "Color"]:
        dst = l.to_socket; nt.links.remove(l); link(nt, gm.outputs[0], dst)
    link(nt, col.outputs["Color"], gm.inputs[0])
    fe = bpy.data.objects.new(name + "_face", None); bpy.context.scene.collection.objects.link(fe)
    fe.parent = o; fe.location = (0.0, -DG.R * 0.95, DG.FZ)            # focus target on the face
    o.scale = (scale, scale, scale)
    o.rotation_mode = "QUATERNION"
    return o


def lying(o, xy, rot_euler, floor_z=0.0, spin=0.0):
    """pose the daruma at rest: spin about its own axis, rotation (euler xyz), then lifted so its lowest point touches floor_z at xy."""
    V, _, _ = DG.grid(NU=96, NZ=60)
    q = Euler(rot_euler, "XYZ").to_quaternion() @ Quaternion((0, 0, 1), spin)
    Rm = np.array(q.to_matrix())
    Vw = V @ Rm.T
    c = Vw.mean(0)
    o.rotation_mode = "QUATERNION"; o.rotation_quaternion = q
    o.location = (xy[0] - c[0], xy[1] - c[1], floor_z - Vw[:, 2].min())
    return o


def place_daruma(o, poses, start=1, base=(0, 0, 0), yaw=0.0):
    """key the daruma from a list of (origin xyz, 3x3 rotation) in the base frame, starting at frame start."""
    for f, (org, Rm) in enumerate(poses, start=start):
        Rb = Matrix.Rotation(yaw(f) if callable(yaw) else yaw, 3, "Z")
        Rw = Rb @ Matrix(np.asarray(Rm).tolist())
        o.location = Vector(base) + Rb @ Vector(org)
        o.rotation_quaternion = Rw.to_quaternion()
        o.keyframe_insert("location", frame=f); o.keyframe_insert("rotation_quaternion", frame=f)


# ============================================================================ the set
def plaster(name="plaster", color=(0.55, 0.52, 0.47)):
    m, nt = mat(name); p, _ = principled(nt)
    tc = node(nt, "ShaderNodeTexCoord")
    nz = node(nt, "ShaderNodeTexNoise", Scale=6.0, Detail=8.0, Roughness=0.6)
    nz2 = node(nt, "ShaderNodeTexNoise", Scale=180.0, Detail=4.0)
    link(nt, tc.outputs["Object"], nz.inputs["Vector"]); link(nt, tc.outputs["Object"], nz2.inputs["Vector"])
    c = mix_rgb(nt, math_node(nt, "MULTIPLY", nz.outputs[0], 0.5), (*color, 1), (color[0] * 0.82, color[1] * 0.80, color[2] * 0.78, 1))
    link(nt, c, p.inputs["Base Color"]); p.inputs["Roughness"].default_value = 0.92
    bp = node(nt, "ShaderNodeBump"); bp.inputs["Strength"].default_value = 0.12; bp.inputs["Distance"].default_value = 0.001
    link(nt, nz2.outputs[0], bp.inputs["Height"]); link(nt, bp.outputs[0], p.inputs["Normal"])
    return m


def wood(name="wood", c1=(0.16, 0.085, 0.04), c2=(0.27, 0.15, 0.075), scale=14.0, rough=0.42, coat=0.25, along="X"):
    m, nt = mat(name); p, _ = principled(nt)
    tc = node(nt, "ShaderNodeTexCoord")
    mp = node(nt, "ShaderNodeMapping")
    if along == "Y": mp.inputs["Rotation"].default_value = (0, 0, math.pi / 2)
    link(nt, tc.outputs["Object"], mp.inputs["Vector"])
    sc = node(nt, "ShaderNodeMapping"); sc.inputs["Scale"].default_value = (0.08, 1.0, 1.0)
    link(nt, mp.outputs[0], sc.inputs["Vector"])
    wv = node(nt, "ShaderNodeTexWave", wave_type="RINGS"); wv.inputs["Scale"].default_value = scale
    wv.inputs["Distortion"].default_value = 7.0; wv.inputs["Detail"].default_value = 5.0
    link(nt, sc.outputs[0], wv.inputs["Vector"])
    nz = node(nt, "ShaderNodeTexNoise", Scale=40.0, Detail=6.0)
    link(nt, sc.outputs[0], nz.inputs["Vector"])
    f = math_node(nt, "ADD", math_node(nt, "MULTIPLY", wv.outputs["Fac"], 0.8), math_node(nt, "MULTIPLY", nz.outputs[0], 0.3))
    c = mix_rgb(nt, f, (*c1, 1), (*c2, 1))
    link(nt, c, p.inputs["Base Color"]); p.inputs["Roughness"].default_value = rough; p.inputs["Coat Weight"].default_value = coat
    bp = node(nt, "ShaderNodeBump"); bp.inputs["Strength"].default_value = 0.08; bp.inputs["Distance"].default_value = 0.0006
    link(nt, f, bp.inputs["Height"]); link(nt, bp.outputs[0], p.inputs["Normal"])
    return m


def pbr(name, aid, size=1.0, tint=(1, 1, 1), rough=(0.0, 1.0), coat=0.0, bump=1.0, sat=1.0, val=1.0):
    """CC0 Poly Haven maps (tex/ph/<aid>/diff, nor, rough), box-projected in object space; size = metres per tile."""
    m, nt = mat(name); p, _ = principled(nt)
    tc = node(nt, "ShaderNodeTexCoord"); mp = node(nt, "ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (1 / size, 1 / size, 1 / size); link(nt, tc.outputs["Object"], mp.inputs["Vector"])
    d = TEX / "ph" / aid
    def t(fn, nc):
        n = tex_node(nt, d / fn, noncolor=nc, interp="Linear", vec=mp.outputs[0]); n.projection = "BOX"; n.projection_blend = 0.25
        return n
    dif = t("diff.jpg", False)
    hs = node(nt, "ShaderNodeHueSaturation"); hs.inputs["Saturation"].default_value = sat; hs.inputs["Value"].default_value = val
    link(nt, dif.outputs["Color"], hs.inputs["Color"])
    link(nt, mix_rgb(nt, 1.0, hs.outputs[0], (*tint, 1), blend="MULTIPLY"), p.inputs["Base Color"])
    if (d / "rough.jpg").exists():
        rr = t("rough.jpg", True); mr = node(nt, "ShaderNodeMapRange")
        mr.inputs[3].default_value, mr.inputs[4].default_value = rough
        link(nt, rr.outputs["Color"], mr.inputs[0]); link(nt, mr.outputs[0], p.inputs["Roughness"])
    if (d / "nor.jpg").exists():
        nn = t("nor.jpg", True); nm = node(nt, "ShaderNodeNormalMap"); nm.inputs["Strength"].default_value = bump
        link(nt, nn.outputs["Color"], nm.inputs["Color"]); link(nt, nm.outputs[0], p.inputs["Normal"])
    p.inputs["Coat Weight"].default_value = coat
    return m


def _blend3(nt, socks, ws):
    """weighted sum of three colour/vector sockets by three weights, normalised."""
    tot = math_node(nt, "ADD", math_node(nt, "ADD", ws[0], ws[1]), ws[2])
    acc = None
    for s, w in zip(socks, ws):
        sc = node(nt, "ShaderNodeVectorMath", operation="SCALE"); link(nt, s, sc.inputs[0]); link(nt, math_node(nt, "DIVIDE", w, tot), sc.inputs["Scale"])
        if acc is None: acc = sc.outputs[0]
        else:
            ad = node(nt, "ShaderNodeVectorMath", operation="ADD"); link(nt, acc, ad.inputs[0]); link(nt, sc.outputs[0], ad.inputs[1]); acc = ad.outputs[0]
    return acc


def wood_grain(name, aid, size=0.6, along="X", grain="V", tint=(1, 1, 1), rough=(0.3, 0.6), coat=0.0, coat_rough=0.3,
               bump=0.25, sat=1.0, val=1.0, jitter=0.12):
    """CC0 photo wood projected tri-planar in object space with the grain kept along the member's long axis on every
    face (no smeared side faces), and a random offset and tone per object so no two members repeat.
    grain: 'V' if the photo's grain runs up the image, 'U' if across."""
    m, nt = mat(name); p, _ = principled(nt)
    tc = node(nt, "ShaderNodeTexCoord"); oi = node(nt, "ShaderNodeObjectInfo")
    sep = node(nt, "ShaderNodeSeparateXYZ"); link(nt, tc.outputs["Object"], sep.inputs[0])
    geo = node(nt, "ShaderNodeNewGeometry")
    vt = node(nt, "ShaderNodeVectorTransform", vector_type="NORMAL", convert_from="WORLD", convert_to="OBJECT")
    link(nt, geo.outputs["Normal"], vt.inputs[0])
    ns = node(nt, "ShaderNodeSeparateXYZ"); link(nt, vt.outputs[0], ns.inputs[0])
    ax = {"X": 0, "Y": 1, "Z": 2}[along]
    P = [sep.outputs[i] for i in range(3)]
    d = TEX / "ph" / aid
    off = math_node(nt, "MULTIPLY", oi.outputs["Random"], 23.7)
    cols, rgs, ws = [], [], []
    for n_ax in range(3):
        plane = [i for i in range(3) if i != n_ax]
        if n_ax == ax: u, v = P[plane[0]], P[plane[1]]
        else:
            o_ax = [i for i in plane if i != ax][0]
            u, v = (P[o_ax], P[ax]) if grain == "V" else (P[ax], P[o_ax])
        cx = node(nt, "ShaderNodeCombineXYZ")
        link(nt, math_node(nt, "ADD", math_node(nt, "DIVIDE", u, size), off), cx.inputs[0])
        link(nt, math_node(nt, "ADD", math_node(nt, "DIVIDE", v, size), math_node(nt, "MULTIPLY", off, 1.37)), cx.inputs[1])
        cols.append(tex_node(nt, d / "diff.jpg", vec=cx.outputs[0], interp="Linear").outputs["Color"])
        rgs.append(tex_node(nt, d / "rough.jpg", noncolor=True, vec=cx.outputs[0], interp="Linear").outputs["Color"])
        ws.append(math_node(nt, "POWER", math_node(nt, "ABSOLUTE", ns.outputs[n_ax]), 6.0))
    col = _blend3(nt, cols, ws); rg = _blend3(nt, rgs, ws)
    hs = node(nt, "ShaderNodeHueSaturation"); hs.inputs["Saturation"].default_value = sat
    link(nt, math_node(nt, "ADD", val * (1 - jitter / 2), math_node(nt, "MULTIPLY", math_node(nt, "FRACT", math_node(nt, "MULTIPLY", oi.outputs["Random"], 7.31)), val * jitter)), hs.inputs["Value"])
    link(nt, col, hs.inputs["Color"])
    link(nt, mix_rgb(nt, 1.0, hs.outputs[0], (*tint, 1), blend="MULTIPLY"), p.inputs["Base Color"])
    rs = node(nt, "ShaderNodeSeparateXYZ"); link(nt, rg, rs.inputs[0])
    mr = node(nt, "ShaderNodeMapRange"); mr.inputs[3].default_value, mr.inputs[4].default_value = rough
    link(nt, rs.outputs[0], mr.inputs[0]); link(nt, mr.outputs[0], p.inputs["Roughness"])
    bw = node(nt, "ShaderNodeRGBToBW"); link(nt, col, bw.inputs[0])
    bp = node(nt, "ShaderNodeBump", Strength=bump, Distance=0.0004); link(nt, bw.outputs[0], bp.inputs["Height"]); link(nt, bp.outputs[0], p.inputs["Normal"])
    p.inputs["Coat Weight"].default_value = coat; p.inputs["Coat Roughness"].default_value = coat_rough
    link(nt, bp.outputs[0], p.inputs["Coat Normal"])
    return m


def floor_boards(name, aid="laminate_floor_02", tile=1.2, rows=8, seam0=0.0596, along="Y", x0=-0.90, rough=(0.28, 0.55),
                 coat=0.18, val=1.0, sat=1.0, tint=(1, 1, 1), jitter=0.16):
    """house floor (top face of one box): each board across the floor draws its own random row and its own random
    stretch of a CC0 plank photo, so no board repeats its neighbour; the photo's own seams land on the board edges
    (rows of the photo are 1/rows of the tile, the first seam at v = seam0). A tone per board, faint traffic wear."""
    m, nt = mat(name); p, _ = principled(nt)
    tc = node(nt, "ShaderNodeTexCoord"); sep = node(nt, "ShaderNodeSeparateXYZ"); link(nt, tc.outputs["Object"], sep.inputs[0])
    al = sep.outputs[1 if along == "Y" else 0]; ac = sep.outputs[0 if along == "Y" else 1]
    w = tile / rows
    q = math_node(nt, "DIVIDE", math_node(nt, "SUBTRACT", ac, x0), w)
    idx = math_node(nt, "FLOOR", q); fr = math_node(nt, "FRACT", q)
    wn = node(nt, "ShaderNodeTexWhiteNoise"); wn.noise_dimensions = "1D"; link(nt, math_node(nt, "ADD", idx, 0.37), wn.inputs["W"])
    rc = node(nt, "ShaderNodeSeparateColor"); link(nt, wn.outputs["Color"], rc.inputs[0])
    k = math_node(nt, "FLOOR", math_node(nt, "MULTIPLY", wn.outputs["Value"], rows - 0.001))
    v = math_node(nt, "ADD", seam0, math_node(nt, "DIVIDE", math_node(nt, "ADD", k, math_node(nt, "ADD", math_node(nt, "MULTIPLY", fr, 0.985), 0.0075)), rows))
    u = math_node(nt, "ADD", math_node(nt, "DIVIDE", al, tile), math_node(nt, "MULTIPLY", rc.outputs[0], 17.0))
    cx = node(nt, "ShaderNodeCombineXYZ"); link(nt, u, cx.inputs[0]); link(nt, v, cx.inputs[1])
    d = TEX / "ph" / aid
    dif = tex_node(nt, d / "diff.jpg", vec=cx.outputs[0], interp="Linear")
    rr = tex_node(nt, d / "rough.jpg", noncolor=True, vec=cx.outputs[0], interp="Linear")
    hs = node(nt, "ShaderNodeHueSaturation"); hs.inputs["Saturation"].default_value = sat
    link(nt, math_node(nt, "ADD", val * (1 - jitter / 2), math_node(nt, "MULTIPLY", rc.outputs[1], val * jitter)), hs.inputs["Value"])
    link(nt, math_node(nt, "ADD", 0.49, math_node(nt, "MULTIPLY", rc.outputs[2], 0.02)), hs.inputs["Hue"])
    link(nt, dif.outputs["Color"], hs.inputs["Color"])
    col = mix_rgb(nt, 1.0, hs.outputs[0], (*tint, 1), blend="MULTIPLY")
    # the seam between boards: a hairline of grime exactly on the board edge
    edge = math_node(nt, "MINIMUM", fr, math_node(nt, "SUBTRACT", 1.0, fr))
    seam = math_node(nt, "SUBTRACT", 1.0, math_node(nt, "MULTIPLY", edge, 1.0 / 0.012, clamp=True))
    col = mix_rgb(nt, math_node(nt, "MULTIPLY", seam, 0.55), col, (0.03, 0.022, 0.015, 1))
    # wear: the walked line from the step to the back is a little paler and duller
    wz = node(nt, "ShaderNodeTexNoise", Scale=2.2, Detail=4.0); link(nt, tc.outputs["Object"], wz.inputs["Vector"])
    path = node(nt, "ShaderNodeMapRange", interpolation_type="SMOOTHSTEP"); link(nt, math_node(nt, "ABSOLUTE", math_node(nt, "ADD", ac, 0.05)), path.inputs[0])
    path.inputs[1].default_value, path.inputs[2].default_value = 0.0, 0.55; path.inputs[3].default_value, path.inputs[4].default_value = 1.0, 0.0
    wear = math_node(nt, "MULTIPLY", math_node(nt, "MULTIPLY", path.outputs[0], wz.outputs[0]), 0.35)
    col = mix_rgb(nt, wear, col, (0.42, 0.34, 0.25, 1))
    link(nt, col, p.inputs["Base Color"])
    mr = node(nt, "ShaderNodeMapRange"); mr.inputs[3].default_value, mr.inputs[4].default_value = rough
    link(nt, rr.outputs["Color"], mr.inputs[0]); link(nt, math_node(nt, "ADD", mr.outputs[0], math_node(nt, "MULTIPLY", wear, 0.4)), p.inputs["Roughness"])
    bw = node(nt, "ShaderNodeRGBToBW"); link(nt, dif.outputs["Color"], bw.inputs[0])
    h = math_node(nt, "SUBTRACT", math_node(nt, "MULTIPLY", bw.outputs[0], 0.4), math_node(nt, "MULTIPLY", seam, 1.0))
    bp = node(nt, "ShaderNodeBump", Strength=0.35, Distance=0.0008); link(nt, h, bp.inputs["Height"]); link(nt, bp.outputs[0], p.inputs["Normal"])
    p.inputs["Coat Weight"].default_value = coat; p.inputs["Coat Roughness"].default_value = 0.22
    return m


def plaster_wall(name, aid="white_plaster_02", size=1.6, tint=(1.0, 0.94, 0.83), val=1.45, sat=0.55, grime=1.0,
                 switch=(-0.89, 1.39, 1.21)):
    """sand-finish plaster (juraku-kabe look) from a CC0 photo at true scale, a slow unevenness over metres so the tile
    never reads, and the wear of a lived-in genkan: grime and scuffs along the floor line (tile floor z = 0, house
    floor beyond the step), finger grime round the light switch."""
    m = pbr(name, aid, size, tint=tint, rough=(0.82, 0.97), sat=sat, val=val, bump=0.7)
    nt = m.node_tree; p = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    base = p.inputs["Base Color"].links[0].from_socket
    geo = node(nt, "ShaderNodeNewGeometry"); sp = node(nt, "ShaderNodeSeparateXYZ"); link(nt, geo.outputs["Position"], sp.inputs[0])
    big = node(nt, "ShaderNodeTexNoise", Scale=0.8, Detail=3.0, Roughness=0.5); link(nt, geo.outputs["Position"], big.inputs["Vector"])
    bm = node(nt, "ShaderNodeMapRange"); link(nt, big.outputs[0], bm.inputs[0]); bm.inputs[1].default_value, bm.inputs[2].default_value = 0.35, 0.65
    bm.inputs[3].default_value, bm.inputs[4].default_value = 0.0, 0.22
    col = mix_rgb(nt, bm.outputs[0], base, (0.70, 0.64, 0.56, 1), blend="MULTIPLY")
    if grime > 0:
        zf = math_node(nt, "MULTIPLY", math_node(nt, "GREATER_THAN", sp.outputs[1], STEP_Y), STEP_Z)
        h = math_node(nt, "SUBTRACT", sp.outputs[2], zf)
        fl = node(nt, "ShaderNodeMapRange", interpolation_type="SMOOTHSTEP"); link(nt, h, fl.inputs[0])
        fl.inputs[1].default_value, fl.inputs[2].default_value = 0.0, 0.32; fl.inputs[3].default_value, fl.inputs[4].default_value = 1.0, 0.0
        gn = node(nt, "ShaderNodeTexNoise", Scale=7.0, Detail=10.0, Roughness=0.7); link(nt, geo.outputs["Position"], gn.inputs["Vector"])
        gm = node(nt, "ShaderNodeMapRange"); link(nt, gn.outputs[0], gm.inputs[0]); gm.inputs[1].default_value, gm.inputs[2].default_value = 0.38, 0.62
        g = math_node(nt, "MULTIPLY", math_node(nt, "MULTIPLY", fl.outputs[0], gm.outputs[0]), 0.75 * grime)
        col = mix_rgb(nt, g, col, (0.30, 0.25, 0.19, 1), blend="MULTIPLY")
        # scuffs: short dark streaks a shoe or bag leaves, only low on the wall
        sc = node(nt, "ShaderNodeTexNoise", Scale=1.0, Detail=12.0, Roughness=0.75)
        ms = node(nt, "ShaderNodeMapping"); ms.inputs["Scale"].default_value = (14.0, 14.0, 90.0)
        link(nt, geo.outputs["Position"], ms.inputs["Vector"]); link(nt, ms.outputs[0], sc.inputs["Vector"])
        scm = node(nt, "ShaderNodeMapRange"); link(nt, sc.outputs[0], scm.inputs[0]); scm.inputs[1].default_value, scm.inputs[2].default_value = 0.64, 0.74
        lo = node(nt, "ShaderNodeMapRange", interpolation_type="SMOOTHSTEP"); link(nt, h, lo.inputs[0])
        lo.inputs[1].default_value, lo.inputs[2].default_value = 0.05, 0.55; lo.inputs[3].default_value, lo.inputs[4].default_value = 1.0, 0.0
        col = mix_rgb(nt, math_node(nt, "MULTIPLY", math_node(nt, "MULTIPLY", scm.outputs[0], lo.outputs[0]), 0.45 * grime), col, (0.12, 0.10, 0.08, 1))
        dsw = node(nt, "ShaderNodeVectorMath", operation="DISTANCE"); link(nt, geo.outputs["Position"], dsw.inputs[0]); dsw.inputs[1].default_value = switch
        sw = node(nt, "ShaderNodeMapRange", interpolation_type="SMOOTHSTEP"); link(nt, dsw.outputs["Value"], sw.inputs[0])
        sw.inputs[1].default_value, sw.inputs[2].default_value = 0.04, 0.17; sw.inputs[3].default_value, sw.inputs[4].default_value = 1.0, 0.0
        col = mix_rgb(nt, math_node(nt, "MULTIPLY", math_node(nt, "MULTIPLY", sw.outputs[0], gm.outputs[0]), 0.55 * grime), col, (0.40, 0.34, 0.27, 1), blend="MULTIPLY")
    link(nt, col, p.inputs["Base Color"])
    return m


def kasumi(name="frosted"):
    """kasumi (mist) pattern glass of an old genkan door. Rolled glass: a soft irregular relief a centimetre or two
    across over a fine stipple. Camera (and the ray inside the pane) refract roughly through the relief, so what is
    outside reads only as soft shapes and lights; every other ray sees the old frosted mix, so the light and the shadows
    that fall through the door into the genkan are what they were."""
    m, nt = mat(name)
    out = node(nt, "ShaderNodeOutputMaterial")
    tc = node(nt, "ShaderNodeTexCoord")
    n1 = node(nt, "ShaderNodeTexNoise", Scale=34.0, Detail=5.0, Roughness=0.55, Distortion=0.8); link(nt, tc.outputs["Object"], n1.inputs["Vector"])
    n2 = node(nt, "ShaderNodeTexNoise", Scale=9.0, Detail=2.0, Distortion=1.5); link(nt, tc.outputs["Object"], n2.inputs["Vector"])
    vo = node(nt, "ShaderNodeTexVoronoi", Scale=260.0); vo.feature = "SMOOTH_F1"; link(nt, tc.outputs["Object"], vo.inputs["Vector"])
    h = math_node(nt, "ADD", math_node(nt, "ADD", n1.outputs[0], math_node(nt, "MULTIPLY", n2.outputs[0], 0.6)), math_node(nt, "MULTIPLY", vo.outputs["Distance"], 0.18))
    bp = node(nt, "ShaderNodeBump", Strength=0.38, Distance=0.0012); link(nt, h, bp.inputs["Height"])
    rf = node(nt, "ShaderNodeBsdfRefraction"); rf.inputs["IOR"].default_value = 1.5; rf.inputs["Roughness"].default_value = 0.07
    rf.inputs["Color"].default_value = (0.90, 0.93, 0.91, 1); link(nt, bp.outputs[0], rf.inputs["Normal"])
    tr = node(nt, "ShaderNodeBsdfTranslucent"); tr.inputs["Color"].default_value = (0.86, 0.88, 0.90, 1); link(nt, bp.outputs[0], tr.inputs["Normal"])
    gl = node(nt, "ShaderNodeBsdfGlossy"); gl.inputs["Roughness"].default_value = 0.10; link(nt, bp.outputs[0], gl.inputs["Normal"])
    fr = node(nt, "ShaderNodeFresnel"); fr.inputs["IOR"].default_value = 1.5; link(nt, bp.outputs[0], fr.inputs["Normal"])
    c1 = node(nt, "ShaderNodeMixShader"); c1.inputs[0].default_value = 0.86; link(nt, tr.outputs[0], c1.inputs[1]); link(nt, rf.outputs[0], c1.inputs[2])
    c2 = node(nt, "ShaderNodeMixShader"); link(nt, fr.outputs[0], c2.inputs[0]); link(nt, c1.outputs[0], c2.inputs[1]); link(nt, gl.outputs[0], c2.inputs[2])
    tr2 = node(nt, "ShaderNodeBsdfTranslucent"); tr2.inputs["Color"].default_value = (0.86, 0.88, 0.90, 1)
    tp = node(nt, "ShaderNodeBsdfTransparent"); tp.inputs["Color"].default_value = (0.25, 0.26, 0.27, 1)
    o1 = node(nt, "ShaderNodeMixShader"); o1.inputs[0].default_value = 0.12; link(nt, tr2.outputs[0], o1.inputs[1]); link(nt, tp.outputs[0], o1.inputs[2])
    o2 = node(nt, "ShaderNodeMixShader"); link(nt, fr.outputs[0], o2.inputs[0]); link(nt, o1.outputs[0], o2.inputs[1]); link(nt, gl.outputs[0], o2.inputs[2])
    lp = node(nt, "ShaderNodeLightPath")
    cam = math_node(nt, "MAXIMUM", lp.outputs["Is Camera Ray"], math_node(nt, "MINIMUM", lp.outputs["Is Transmission Ray"], math_node(nt, "SUBTRACT", 1.0, lp.outputs["Is Shadow Ray"])))
    fin = node(nt, "ShaderNodeMixShader"); link(nt, cam, fin.inputs[0]); link(nt, o2.outputs[0], fin.inputs[1]); link(nt, c2.outputs[0], fin.inputs[2])
    link(nt, fin.outputs[0], out.inputs[0])
    return m


def frosted(name="frosted"):
    return kasumi(name)


def araidashi(name="tataki", dust=0.0):
    """arai-dashi tataki: river pebbles (5-12 mm) washed out of grey cement, the classic genkan floor.
    Voronoi cells (domain-warped so pebbles are not round stamps), random palette per pebble, matte cement between."""
    m, nt = mat(name); p, _ = principled(nt)
    tc = node(nt, "ShaderNodeTexCoord")
    wn = node(nt, "ShaderNodeTexNoise", Scale=45.0, Detail=2.0); link(nt, tc.outputs["Object"], wn.inputs["Vector"])
    wc = node(nt, "ShaderNodeVectorMath", operation="SUBTRACT"); link(nt, wn.outputs["Color"], wc.inputs[0]); wc.inputs[1].default_value = (0.5, 0.5, 0.5)
    ws = node(nt, "ShaderNodeVectorMath", operation="SCALE"); link(nt, wc.outputs[0], ws.inputs[0]); ws.inputs["Scale"].default_value = 0.006
    wv = node(nt, "ShaderNodeVectorMath", operation="ADD"); link(nt, tc.outputs["Object"], wv.inputs[0]); link(nt, ws.outputs[0], wv.inputs[1])
    def vor(feature, scale):
        v = node(nt, "ShaderNodeTexVoronoi", Scale=scale, Randomness=1.0); v.feature = feature; v.voronoi_dimensions = "3D"
        link(nt, wv.outputs[0], v.inputs["Vector"]); return v
    vc = vor("F1", 105.0); ve = vor("DISTANCE_TO_EDGE", 105.0)
    # each pebble sits in the cement a little differently: a random cut of the edge distance
    sep = node(nt, "ShaderNodeSeparateColor"); link(nt, vc.outputs["Color"], sep.inputs[0])
    lo = math_node(nt, "ADD", math_node(nt, "MULTIPLY", sep.outputs[1], 0.06), 0.045)
    pe = math_node(nt, "MULTIPLY", math_node(nt, "SUBTRACT", ve.outputs["Distance"], lo), 5.0, clamp=True)
    rad = math_node(nt, "ADD", math_node(nt, "MULTIPLY", sep.outputs[2], 0.18), 0.42)      # rounded river stones, not crazy paving
    pr_ = math_node(nt, "MULTIPLY", math_node(nt, "SUBTRACT", rad, vc.outputs["Distance"]), 6.0, clamp=True)
    peb = math_node(nt, "MINIMUM", pe, pr_)
    dome = math_node(nt, "POWER", peb, 0.45)
    # pebble colours: dark basalt, grey granite, warm brown, white quartz, black
    cr = node(nt, "ShaderNodeValToRGB"); cr.color_ramp.interpolation = "CONSTANT"; link(nt, sep.outputs[0], cr.inputs[0])
    pal = [(0.0, (0.055, 0.055, 0.058)), (0.22, (0.16, 0.155, 0.15)), (0.45, (0.26, 0.25, 0.24)), (0.62, (0.25, 0.19, 0.13)),
           (0.78, (0.42, 0.40, 0.37)), (0.90, (0.09, 0.085, 0.08))]
    el = cr.color_ramp.elements
    while len(el) < len(pal): el.new(0.5)
    for e, (pos, c) in zip(el, pal): e.position = pos; e.color = (*c, 1.0)
    # speckle inside each stone (granite grain)
    gr = node(nt, "ShaderNodeTexNoise", Scale=900.0, Detail=4.0); link(nt, tc.outputs["Object"], gr.inputs["Vector"])
    stone = mix_rgb(nt, math_node(nt, "MULTIPLY", gr.outputs[0], 0.35), cr.outputs[0], (0.5, 0.5, 0.5, 1), blend="OVERLAY")
    cn = node(nt, "ShaderNodeTexNoise", Scale=12.0, Detail=5.0); link(nt, tc.outputs["Object"], cn.inputs["Vector"])
    cement = mix_rgb(nt, cn.outputs[0], (0.20, 0.195, 0.185, 1), (0.30, 0.29, 0.275, 1))
    col = mix_rgb(nt, math_node(nt, "MULTIPLY", peb, 1.6, clamp=True), cement, stone)
    col = mix_rgb(nt, math_node(nt, "MULTIPLY", math_node(nt, "SUBTRACT", 1.0, math_node(nt, "POWER", peb, 0.35)), 0.55), col, (0.05, 0.048, 0.045, 1), blend="MULTIPLY")   # grime in the crevices round each stone
    if dust > 0:
        dn = node(nt, "ShaderNodeTexNoise", Scale=7.0, Detail=6.0, Roughness=0.65); link(nt, tc.outputs["Object"], dn.inputs["Vector"])
        dm = node(nt, "ShaderNodeMapRange"); link(nt, dn.outputs[0], dm.inputs[0]); dm.inputs[1].default_value = 0.42; dm.inputs[2].default_value = 0.70
        dm.inputs[4].default_value = dust
        col = mix_rgb(nt, math_node(nt, "MULTIPLY", dm.outputs[0], math_node(nt, "SUBTRACT", 1.0, math_node(nt, "MULTIPLY", dome, 0.6))), col, (0.50, 0.48, 0.44, 1))
    link(nt, col, p.inputs["Base Color"])
    # washed stones are smooth and a little glossy on top; cement is dead matte
    rg = math_node(nt, "ADD", 0.88, math_node(nt, "MULTIPLY", dome, -0.58))
    link(nt, math_node(nt, "ADD", rg, math_node(nt, "MULTIPLY", gr.outputs[0], 0.12)), p.inputs["Roughness"])
    gb = node(nt, "ShaderNodeTexNoise", Scale=2400.0, Detail=2.0); link(nt, tc.outputs["Object"], gb.inputs["Vector"])
    h = math_node(nt, "ADD", dome, math_node(nt, "MULTIPLY", gb.outputs[0], math_node(nt, "SUBTRACT", 1.0, peb)))
    bp = node(nt, "ShaderNodeBump", Strength=0.8, Distance=0.0022); link(nt, h, bp.inputs["Height"]); link(nt, bp.outputs[0], p.inputs["Normal"])
    return m


def tile_floor(name="tataki"):
    """grey granite-chip terrazzo slabs (common genkan tataki), 30 cm squares, worn path down the middle."""
    m, nt = mat(name); p, _ = principled(nt)
    tc = node(nt, "ShaderNodeTexCoord")
    br = node(nt, "ShaderNodeTexBrick", offset=0.0, squash=1.0)
    br.inputs["Scale"].default_value = 1.0; br.inputs["Mortar Size"].default_value = 0.003
    br.inputs["Brick Width"].default_value = 0.30; br.inputs["Row Height"].default_value = 0.30
    br.inputs["Color1"].default_value = (0.25, 0.245, 0.235, 1); br.inputs["Color2"].default_value = (0.21, 0.205, 0.20, 1)
    br.inputs["Mortar"].default_value = (0.13, 0.125, 0.12, 1)
    link(nt, tc.outputs["Object"], br.inputs["Vector"])
    vor = node(nt, "ShaderNodeTexVoronoi"); vor.inputs["Scale"].default_value = 520.0
    link(nt, tc.outputs["Object"], vor.inputs["Vector"])
    chips = math_node(nt, "GREATER_THAN", vor.outputs["Distance"], 0.42)
    c = mix_rgb(nt, math_node(nt, "MULTIPLY", chips, 0.30), br.outputs["Color"], (0.42, 0.40, 0.38, 1))
    vor2 = node(nt, "ShaderNodeTexVoronoi"); vor2.inputs["Scale"].default_value = 90.0
    link(nt, tc.outputs["Object"], vor2.inputs["Vector"])
    dark = math_node(nt, "GREATER_THAN", vor2.outputs["Distance"], 0.55)
    c = mix_rgb(nt, math_node(nt, "MULTIPLY", dark, 0.35), c, (0.10, 0.095, 0.09, 1))
    nz = node(nt, "ShaderNodeTexNoise", Scale=3.0, Detail=6.0); link(nt, tc.outputs["Object"], nz.inputs["Vector"])
    c = mix_rgb(nt, math_node(nt, "MULTIPLY", nz.outputs[0], 0.35), c, (0.10, 0.095, 0.09, 1), blend="MULTIPLY")
    link(nt, c, p.inputs["Base Color"])
    rr = node(nt, "ShaderNodeMapRange"); rr.inputs[3].default_value = 0.28; rr.inputs[4].default_value = 0.55
    link(nt, nz.outputs[0], rr.inputs[0]); link(nt, rr.outputs[0], p.inputs["Roughness"])
    bp = node(nt, "ShaderNodeBump"); bp.inputs["Strength"].default_value = 0.25; bp.inputs["Distance"].default_value = 0.0012
    link(nt, br.outputs["Fac"], bp.inputs["Height"]); link(nt, bp.outputs[0], p.inputs["Normal"])
    return m


def box(name, lo, hi, m, bevel=0.0):
    return k3d.solid_box(name, lo, hi, material=m, bevel=bevel)



def cab_dressing():
    """things on the getabako top behind the daruma: a glazed key tray with two keys, a bud vase with a twig."""
    glaze = simple("tray_glaze", (0.62, 0.66, 0.70), rough=0.12, coat=0.3)
    bpy.ops.mesh.primitive_cylinder_add(vertices=64, radius=0.055, depth=0.014, location=(0.775, 0.955, CAB_TOP + 0.007))
    tr = bpy.context.active_object; tr.name = "key_tray"; tr.scale = (1.0, 0.72, 1.0); tr.data.materials.append(glaze)
    bv = tr.modifiers.new("bev", "BEVEL"); bv.width = 0.004; bv.segments = 4
    bpy.ops.object.shade_smooth()
    brass = simple("key_brass", (0.72, 0.55, 0.30), rough=0.28, metal=1.0)
    steel = simple("key_steel", (0.70, 0.70, 0.72), rough=0.22, metal=1.0)
    for k, (dx, dy, yaw, m_) in enumerate(((-0.012, 0.004, 0.5, brass), (0.016, -0.006, -0.9, steel))):
        bpy.ops.mesh.primitive_cube_add(size=1, location=(0.775 + dx, 0.955 + dy, CAB_TOP + 0.0155))
        kb = bpy.context.active_object; kb.scale = (0.042, 0.009, 0.0015); kb.rotation_euler = (0, 0, yaw); kb.data.materials.append(m_)
        bpy.ops.mesh.primitive_torus_add(major_radius=0.009, minor_radius=0.0012, location=(0.775 + dx - 0.024 * math.cos(yaw), 0.955 + dy - 0.024 * math.sin(yaw), CAB_TOP + 0.0155))
        bpy.context.active_object.data.materials.append(steel)
    # bud vase: a lathe profile, ash glaze
    prof_ = [(0.0, 0.0), (0.020, 0.0), (0.026, 0.02), (0.027, 0.05), (0.020, 0.085), (0.008, 0.11), (0.007, 0.13), (0.009, 0.135)]
    n = 48; V = []; F = []
    for (r_, z_) in prof_:
        for j in range(n):
            a_ = 2 * math.pi * j / n; V.append((0.84 + r_ * math.cos(a_), 0.97 + r_ * math.sin(a_), CAB_TOP + z_))
    for i in range(len(prof_) - 1):
        for j in range(n):
            F.append((i * n + j, i * n + (j + 1) % n, (i + 1) * n + (j + 1) % n, (i + 1) * n + j))
    vase = k3d.mesh_object("bud_vase", np.array(V), F, smooth_angle=1.2, material=simple("ash_glaze", (0.30, 0.26, 0.20), rough=0.25, coat=0.4))
    tw = bpy.data.curves.new("twig", "CURVE"); tw.dimensions = "3D"; tw.bevel_depth = 0.0016
    sp = tw.splines.new("BEZIER"); pts = [(0.84, 0.97, CAB_TOP + 0.12), (0.835, 0.975, CAB_TOP + 0.22), (0.86, 0.98, CAB_TOP + 0.31)]
    sp.bezier_points.add(len(pts) - 1)
    for bp_, p_ in zip(sp.bezier_points, pts):
        bp_.co = p_; bp_.handle_left_type = bp_.handle_right_type = "AUTO"
    to = bpy.data.objects.new("twig", tw); bpy.context.scene.collection.objects.link(to)
    to.data.materials.append(simple("twig_bark", (0.10, 0.06, 0.035), rough=0.7))
    return vase

def ph_model(aid, names):
    """append objects from a CC0 Poly Haven model (tex/ph/models/<aid>/<aid>.blend) into the scene; returns them by
    their names in the file. Image paths are pinned to the model's own textures folder (farm-safe)."""
    import os
    d = TEX / "ph" / "models" / aid
    with bpy.data.libraries.load(str(d / (aid + ".blend")), link=False) as (src, dst):
        dst.objects = [n for n in names if n in src.objects] if names else [n for n in src.objects]
        want = list(dst.objects)
    out = {}
    for nm, o in zip(want, dst.objects):
        bpy.context.scene.collection.objects.link(o); out[nm] = o
        for ms in o.material_slots:
            if ms.material is None or not ms.material.use_nodes: continue
            for n in ms.material.node_tree.nodes:
                if n.type == "TEX_IMAGE" and n.image is not None:
                    fp = bpy.path.abspath(n.image.filepath)
                    if not os.path.exists(fp):
                        n.image.filepath = str(d / "textures" / os.path.basename(n.image.filepath)); n.image.reload()
    return out


def lathe(name, prof, center, n=64, material=None, smooth=True):
    """a surface of revolution about +Z through center from [(r, z), ...]."""
    V, F = [], []
    for (r_, z_) in prof:
        for j in range(n):
            a_ = 2 * math.pi * j / n; V.append((center[0] + r_ * math.cos(a_), center[1] + r_ * math.sin(a_), center[2] + z_))
    for i in range(len(prof) - 1):
        for j in range(n):
            F.append((i * n + j, i * n + (j + 1) % n, (i + 1) * n + (j + 1) % n, (i + 1) * n + j))
    return k3d.mesh_object(name, np.array(V), F, smooth_angle=1.2 if smooth else 0.3, material=material)


def closed_umbrella(name, canopy_m, handle_m, length=0.64, r_max=0.030, seed=0, kind="J"):
    """a furled umbrella along local +Z from its tip: metal ferrule, the canopy gathered in eight loose folds that
    twist round the shaft and bulge below the runner, a strap, the bare shaft, and a crook (J) or straight handle."""
    g = np.random.default_rng(seed)
    root = bpy.data.objects.new(name, None); bpy.context.scene.collection.objects.link(root)
    steel = bpy.data.materials.get("umb_steel") or simple("umb_steel", (0.62, 0.62, 0.63), rough=0.3, metal=1.0)
    parts = []
    parts.append(lathe(name + "_tip", [(0.0, 0.0), (0.0035, 0.004), (0.0042, 0.05), (0.0045, 0.075)], (0, 0, 0), n=16, material=steel))
    # canopy: rings from the tip (t = 0) to the runner (t = 1)
    z0, z1 = 0.06, 0.06 + length; nr, na = 40, 96
    ph = g.uniform(0, 6.28, 8); amp = g.uniform(0.7, 1.3, 8)
    V, F = [], []
    for i in range(nr + 1):
        t = i / nr; z = z0 + (z1 - z0) * t
        r0 = 0.005 + (r_max - 0.005) * math.sin(math.pi * min(1.0, t * 1.15) ** 0.85) ** 0.9
        if t > 0.87: r0 = r0 * (1 - (t - 0.87) / 0.13) + 0.011 * ((t - 0.87) / 0.13)
        tw = 1.3 * t + 0.25 * math.sin(t * 9 + ph[0])
        for j in range(na):
            a = 2 * math.pi * j / na; k = int(a / (2 * math.pi) * 8) % 8
            fold = abs(math.cos(4 * (a + tw))) ** 0.55
            r = r0 * (0.78 + 0.34 * fold * amp[k] ** 0.5) * (1 + 0.04 * math.sin(a * 3 + t * 20 + ph[k]))
            V.append((r * math.cos(a), r * math.sin(a), z))
    for i in range(nr):
        for j in range(na):
            F.append((i * na + j, i * na + (j + 1) % na, (i + 1) * na + (j + 1) % na, (i + 1) * na + j))
    can = k3d.mesh_object(name + "_canopy", np.array(V), F, smooth_angle=3.0, material=canopy_m); parts.append(can)
    # strap round the waist with its snap
    ts = 0.42; rs = (0.005 + (r_max - 0.005) * math.sin(math.pi * min(1.0, ts * 1.15) ** 0.85) ** 0.9) * 0.95
    parts.append(lathe(name + "_strap", [(rs + 0.0005, -0.011), (rs + 0.0025, -0.010), (rs + 0.0025, 0.010), (rs + 0.0005, 0.011)], (0, 0, z0 + (z1 - z0) * ts), n=48, material=canopy_m))
    # shaft above the runner, then the handle
    zs = z1 + 0.10
    parts.append(lathe(name + "_runner", [(0.004, -0.01), (0.0085, 0.0), (0.0085, 0.025), (0.005, 0.035)], (0, 0, z1 - 0.012), n=24, material=steel))
    parts.append(lathe(name + "_shaft", [(0.0048, 0.0), (0.0048, zs - z1)], (0, 0, z1), n=16, material=steel))
    cu = bpy.data.curves.new(name + "_hcurve", "CURVE"); cu.dimensions = "3D"; cu.bevel_depth = 0.0105 if kind == "J" else 0.013
    cu.bevel_resolution = 4; cu.resolution_u = 16
    sp = cu.splines.new("BEZIER")
    if kind == "J":
        R = 0.045
        pts = [(0, 0, zs - 0.01), (0, 0, zs + 0.09), (R * 0.95, 0, zs + 0.09 + R * 0.95), (2 * R, 0, zs + 0.09), (2 * R, 0, zs + 0.06)]
    else:
        pts = [(0, 0, zs - 0.01), (0, 0, zs + 0.07), (0, 0, zs + 0.13)]
    sp.bezier_points.add(len(pts) - 1)
    for b, pt in zip(sp.bezier_points, pts):
        b.co = pt; b.handle_left_type = b.handle_right_type = "AUTO"
    ho = bpy.data.objects.new(name + "_handle", cu); bpy.context.scene.collection.objects.link(ho)
    ho.data.materials.append(handle_m); parts.append(ho)
    if kind == "J":
        cu.bevel_mode = "ROUND"; cu.use_fill_caps = True
    for q in parts: q.parent = root
    return root


def umbrella_stand(loc=(-0.72, 0.20)):
    """a square glazed-clay umbrella stand (CC0 Poly Haven photoscan 'ceramic_vase_03', 0.16 x 0.16 x 0.45 m) with a
    navy umbrella and a clear vinyl konbini umbrella. The object keeps its origin at mid-height (the quake shots
    rock it and the beam shot lays it on its side about that point)."""
    o = ph_model("ceramic_vase_03", ["ceramic_vase_03"])["ceramic_vase_03"]
    o.data.transform(Matrix.Diagonal((1.45, 1.45, 1.08, 1.0)))
    o.data.transform(Matrix.Translation((0, 0, -0.225)))
    o.location = (loc[0], loc[1], 0.225); o.name = "umbrella_stand"
    # its glaze: a little darker and less pink than the scan's studio white, and a real glaze sheen
    for ms in o.material_slots:
        nt = ms.material.node_tree; p = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
        lk = p.inputs["Base Color"].links
        if lk:
            hs = nt.nodes.new("ShaderNodeHueSaturation"); hs.inputs["Saturation"].default_value = 0.7; hs.inputs["Value"].default_value = 0.9
            nt.links.new(lk[0].from_socket, hs.inputs["Color"])
            mu = nt.nodes.new("ShaderNodeMix"); mu.data_type = "RGBA"; mu.blend_type = "MULTIPLY"; mu.inputs[0].default_value = 1.0
            mu.inputs[7].default_value = (0.30, 0.20, 0.13, 1)                 # a tenmoku-brown glaze over the scan's wear
            nt.links.new(hs.outputs[0], mu.inputs[6]); nt.links.new(mu.outputs[2], p.inputs["Base Color"])
        p.inputs["Coat Weight"].default_value = 0.35; p.inputs["Coat Roughness"].default_value = 0.18
    # interior: a dark well (the scan is open at the top)
    navy, nnt = mat("umb_navy"); np_, _ = principled(nnt)
    wv = node(nnt, "ShaderNodeTexNoise", Scale=900.0, Detail=2.0); tcn = node(nnt, "ShaderNodeTexCoord"); link(nnt, tcn.outputs["Object"], wv.inputs["Vector"])
    np_.inputs["Base Color"].default_value = (0.018, 0.024, 0.055, 1); np_.inputs["Roughness"].default_value = 0.42
    np_.inputs["Sheen Weight"].default_value = 0.5; np_.inputs["Sheen Roughness"].default_value = 0.35
    bpn = node(nnt, "ShaderNodeBump", Strength=0.15, Distance=0.0003); link(nnt, wv.outputs[0], bpn.inputs["Height"]); link(nnt, bpn.outputs[0], np_.inputs["Normal"])
    vinyl, vnt = mat("umb_vinyl"); vp, _ = principled(vnt)
    vp.inputs["Base Color"].default_value = (0.88, 0.92, 0.92, 1); vp.inputs["Roughness"].default_value = 0.30
    vp.inputs["Transmission Weight"].default_value = 0.85; vp.inputs["IOR"].default_value = 1.45
    vn = node(vnt, "ShaderNodeTexNoise", Scale=60.0, Detail=3.0); tcv = node(vnt, "ShaderNodeTexCoord"); link(vnt, tcv.outputs["Object"], vn.inputs["Vector"])
    bpv = node(vnt, "ShaderNodeBump", Strength=0.3, Distance=0.0008); link(vnt, vn.outputs[0], bpv.inputs["Height"]); link(vnt, bpv.outputs[0], vp.inputs["Normal"])
    wood_h = wood_grain("umb_handle_wood", "fine_grained_wood", 0.25, along="Z", rough=(0.25, 0.45), coat=0.5, coat_rough=0.15, val=1.2)
    white_h = simple("umb_handle_white", (0.80, 0.80, 0.78), rough=0.35, coat=0.2)
    base_z = 0.035
    for nm, cm, hm, kind, dx, dy, tilt_x, tilt_y, yaw, sd in (("umbrella_navy", navy, wood_h, "J", -0.025, 0.012, -0.06, -0.13, 2.4, 3),
                                                             ("umbrella_vinyl", vinyl, white_h, "J", 0.022, -0.018, 0.12, 0.06, -0.9, 8)):
        u = closed_umbrella(nm, cm, hm, length=0.60 if kind == "J" else 0.56, seed=sd, kind=kind)
        u.location = (loc[0] + dx, loc[1] + dy, base_z); u.rotation_euler = (tilt_x, tilt_y, yaw)
        bpy.context.view_layer.update()
        mw = u.matrix_world.copy(); u.parent = o; u.matrix_world = mw
    return o


def ceiling_light(cx=0.10, cy=0.60, ceil=2.40, w=0.34, h=0.10):
    """the genkan ceiling light: a square wooden-framed fixture with a frosted washi-acrylic diffuser and a kumiko
    grid under it, flush to the ceiling. The diffuser ('lampshade') glows with a Value node 'glow' that lights()
    drives from the ceiling lamp's energy, so dimming L['ceiling'] dims the fixture too."""
    frame = wood_grain("lamp_frame", "kitchen_wood", 0.3, along="Z", rough=(0.35, 0.6), coat=0.1, val=1.15, sat=0.85, tint=(1.0, 0.93, 0.84))
    frame_x = wood_grain("lamp_frame_x", "kitchen_wood", 0.3, along="X", rough=(0.35, 0.6), coat=0.1, val=1.15, sat=0.85, tint=(1.0, 0.93, 0.84))
    frame_y = wood_grain("lamp_frame_y", "kitchen_wood", 0.3, along="Y", rough=(0.35, 0.6), coat=0.1, val=1.15, sat=0.85, tint=(1.0, 0.93, 0.84))
    m, nt = mat("lampshade"); out = node(nt, "ShaderNodeOutputMaterial")
    tc = node(nt, "ShaderNodeTexCoord")
    fib = node(nt, "ShaderNodeTexNoise", Scale=140.0, Detail=6.0, Roughness=0.7); link(nt, tc.outputs["Object"], fib.inputs["Vector"])
    cl = node(nt, "ShaderNodeTexNoise", Scale=18.0, Detail=3.0); link(nt, tc.outputs["Object"], cl.inputs["Vector"])
    paper = mix_rgb(nt, math_node(nt, "MULTIPLY", math_node(nt, "ADD", fib.outputs[0], math_node(nt, "MULTIPLY", cl.outputs[0], 0.6)), 0.25), (0.93, 0.90, 0.82, 1), (0.78, 0.72, 0.60, 1))
    tr = node(nt, "ShaderNodeBsdfTranslucent"); link(nt, paper, tr.inputs["Color"])
    df = node(nt, "ShaderNodeBsdfDiffuse"); link(nt, paper, df.inputs["Color"])
    em = node(nt, "ShaderNodeEmission"); em.inputs["Color"].default_value = (1.0, 0.80, 0.58, 1)
    gv = value(nt, "glow", 0.0).outputs[0]
    # the glow is uneven like paper over a bulb: brighter in the middle of each face, fibres in it
    gen = node(nt, "ShaderNodeTexCoord"); gsep = node(nt, "ShaderNodeSeparateXYZ"); link(nt, gen.outputs["Generated"], gsep.inputs[0])
    cx_ = math_node(nt, "ABSOLUTE", math_node(nt, "SUBTRACT", gsep.outputs[0], 0.5)); cy_ = math_node(nt, "ABSOLUTE", math_node(nt, "SUBTRACT", gsep.outputs[1], 0.5))
    hot = math_node(nt, "SUBTRACT", 1.0, math_node(nt, "MULTIPLY", math_node(nt, "MAXIMUM", cx_, cy_), 1.1))
    gl = math_node(nt, "MULTIPLY", math_node(nt, "MULTIPLY", gv, math_node(nt, "ADD", 0.45, math_node(nt, "MULTIPLY", hot, 0.75))),
                   math_node(nt, "ADD", 0.85, math_node(nt, "MULTIPLY", fib.outputs[0], 0.3)))
    link(nt, gl, em.inputs["Strength"])
    m1 = node(nt, "ShaderNodeMixShader"); m1.inputs[0].default_value = 0.5; link(nt, df.outputs[0], m1.inputs[1]); link(nt, tr.outputs[0], m1.inputs[2])
    ad = node(nt, "ShaderNodeAddShader"); link(nt, m1.outputs[0], ad.inputs[0]); link(nt, em.outputs[0], ad.inputs[1])
    link(nt, ad.outputs[0], out.inputs[0])
    x0, x1, y0, y1, z0, z1 = cx - w / 2, cx + w / 2, cy - w / 2, cy + w / 2, ceil - h, ceil - 0.012
    shade = box("lampshade", (x0 + 0.008, y0 + 0.008, z0 + 0.004), (x1 - 0.008, y1 - 0.008, z1), m)
    shade.visible_shadow = False
    box("lamp_mount", (x0 - 0.01, y0 - 0.01, z1), (x1 + 0.01, y1 + 0.01, ceil), frame_x, bevel=0.002)
    t = 0.014
    for i, (xx, yy) in enumerate(((x0, y0), (x1 - t, y0), (x0, y1 - t), (x1 - t, y1 - t))):
        box("lamp_post%d" % i, (xx, yy, z0), (xx + t, yy + t, z1), frame, bevel=0.001)
    for zz in (z0, z1 - 0.012):
        box("lamp_rail_a%.2f" % zz, (x0, y0, zz), (x1, y0 + t, zz + 0.012), frame_x, 0.001)
        box("lamp_rail_b%.2f" % zz, (x0, y1 - t, zz), (x1, y1, zz + 0.012), frame_x, 0.001)
        box("lamp_rail_c%.2f" % zz, (x0, y0 + t, zz), (x0 + t, y1 - t, zz + 0.012), frame_y, 0.001)
        box("lamp_rail_d%.2f" % zz, (x1 - t, y0 + t, zz), (x1, y1 - t, zz + 0.012), frame_y, 0.001)
    for k in (1, 2):
        xx = x0 + w * k / 3; yy = y0 + w * k / 3
        box("lamp_kumiko_x%d" % k, (x0 + t, yy - 0.004, z0 - 0.002), (x1 - t, yy + 0.004, z0 + 0.006), frame_x, 0.0005)
        box("lamp_kumiko_y%d" % k, (xx - 0.004, y0 + t, z0 - 0.002), (xx + 0.004, y1 - t, z0 + 0.006), frame_y, 0.0005)
    return {"ceiling_shade": shade}


def genkan(door_open=0.0, dust=0.0):
    """Build the set. Returns dict of the parts shots animate (door panel, clock hands, lights...)."""
    P = {}
    alu = simple("alu", (0.42, 0.42, 0.43), rough=0.32, metal=1.0)
    alu_dark = simple("alu_dark", (0.20, 0.19, 0.18), rough=0.35, metal=1.0)
    # walls: CC0 sand plaster at true scale with the wear of a lived-in entry; ceiling and soffits the same plaster clean
    wall = plaster_wall("plaster")
    wall2 = plaster_wall("plaster2", val=1.30, grime=0.0)
    m_tile = pbr("tataki", "granite_tile_02", 0.9, rough=(0.22, 0.62), val=0.85, bump=0.8)   # photo granite tiles: the procedural pebbles read as a decal
    cab_wood = pbr("cab_wood", "fine_grained_wood", 0.8, rough=(0.45, 0.72), coat=0.06, val=0.9)   # oiled, not mirrored
    # the agari-kamachi: one solid beam, grain along its length on every face, oiled warm brown (no coat tint)
    step_wood = wood_grain("step_wood", "kitchen_wood", 0.55, along="X", grain="V", rough=(0.30, 0.52), coat=0.22, coat_rough=0.2,
                           val=1.05, sat=0.85, tint=(1.0, 0.93, 0.84), jitter=0.0)
    floor_wood = floor_boards("floor_wood", "laminate_floor_02", tile=1.2, val=0.95, sat=0.95)
    door_v = wood_grain("door_wood_v", "fine_grained_wood", 0.5, along="Z", rough=(0.38, 0.62), coat=0.12, val=1.25, tint=(1.0, 0.92, 0.82))
    door_h = wood_grain("door_wood_h", "fine_grained_wood", 0.5, along="X", rough=(0.38, 0.62), coat=0.12, val=1.25, tint=(1.0, 0.92, 0.82))
    trim_y = wood_grain("trim_wood_y", "kitchen_wood", 0.5, along="Y", rough=(0.35, 0.6), coat=0.1, val=1.0, sat=0.85, tint=(1.0, 0.93, 0.84))
    trim_x = wood_grain("trim_wood_x", "kitchen_wood", 0.5, along="X", rough=(0.35, 0.6), coat=0.1, val=1.0, sat=0.85, tint=(1.0, 0.93, 0.84))
    post_z = wood_grain("post_wood", "kitchen_wood", 0.6, along="Z", rough=(0.35, 0.6), coat=0.1, val=1.0, sat=0.85, tint=(1.0, 0.93, 0.84))
    mortar = pbr("riser_mortar", "concrete_floor_02", 0.6, val=0.45, sat=0.4)
    # floor: tataki tiles, the kamachi beam (full step height, a mortar shadow line under it), the house floor
    box("tataki", (-0.90, -0.05, -0.03), (0.90, STEP_Y, 0.0), m_tile)
    box("riser", (-0.90, STEP_Y + 0.012, 0.0), (0.90, STEP_Y + 0.03, 0.035), mortar)
    box("kamachi", (-0.90, STEP_Y, 0.035), (0.90, STEP_Y + 0.13, STEP_Z), step_wood, bevel=0.004)
    box("house_floor", (-0.90, STEP_Y + 0.13, STEP_Z - 0.03), (0.90, 3.2, STEP_Z - 0.0005), floor_wood)
    # walls and ceiling
    box("wall_L", (-1.00, -0.05, -0.03), (-0.90, 3.2, 2.45), wall)
    box("wall_R", (0.90, -0.05, -0.03), (1.00, 3.2, 2.45), wall)
    box("ceiling", (-1.0, -0.05, 2.40), (1.0, 3.2, 2.50), wall2)
    box("wall_back", (-1.0, 3.2, 0.0), (1.0, 3.3, 2.45), wall)
    # timber: corner posts at the door and at the step, skirting (habaki) along the house floor, the lintel (kamoi)
    for nm, lo, hi in (("post_door_L", (-0.90, -0.07, 0.0), (-0.875, 0.045, 2.40)), ("post_door_R", (0.875, -0.07, 0.0), (0.90, 0.045, 2.40)),
                       ("post_step_L", (-0.90, STEP_Y - 0.02, 0.0), (-0.875, STEP_Y + 0.10, 2.40)), ("post_step_R", (0.875, 1.045, 0.0), (0.90, 1.165, 2.40))):
        box(nm, lo, hi, post_z, bevel=0.002)
    box("habaki_L", (-0.90, STEP_Y + 0.10, STEP_Z - 0.01), (-0.888, 3.2, STEP_Z + 0.055), trim_y, bevel=0.001)
    box("habaki_R", (0.888, 1.165, STEP_Z - 0.01), (0.90, 3.2, STEP_Z + 0.055), trim_y, bevel=0.001)
    box("habaki_B", (-0.90, 3.188, STEP_Z - 0.01), (0.90, 3.2, STEP_Z + 0.055), trim_x, bevel=0.001)
    box("kamoi", (-0.90, -0.075, 2.00), (0.90, 0.045, 2.07), trim_x, bevel=0.002)
    box("frame_top", (-0.90, -0.06, 2.07), (0.90, 0.02, 2.40), wall2)
    box("frame_sill", (-0.90, -0.07, -0.005), (0.90, 0.03, 0.012), alu_dark, bevel=0.002)
    # the back of the hall: a wooden-framed sliding door with paper panes (the living room beyond)
    washi = pbr("washi", "rough_linen", 0.35, tint=(1.0, 0.97, 0.90), rough=(0.85, 1.0), sat=0.2, val=1.5, bump=0.3)
    wp_ = next(n for n in washi.node_tree.nodes if n.type == "BSDF_PRINCIPLED"); wp_.inputs["Subsurface Weight"].default_value = 0.0
    bx0, bx1, bz0, bz1, by = -0.55, 0.25, STEP_Z, STEP_Z + 1.80, 3.175
    for nm, lo, hi, m_ in (("bdoor_l", (bx0, by, bz0), (bx0 + 0.04, 3.2, bz1), door_v), ("bdoor_r", (bx1 - 0.04, by, bz0), (bx1, 3.2, bz1), door_v),
                           ("bdoor_b", (bx0, by, bz0), (bx1, 3.2, bz0 + 0.09), door_h), ("bdoor_t", (bx0, by, bz1 - 0.04), (bx1, 3.2, bz1), door_h),
                           ("bdoor_frame", (bx0 - 0.03, 3.19, bz0), (bx1 + 0.03, 3.2, bz1 + 0.04), post_z)):
        box(nm, lo, hi, m_, 0.001)
    box("bdoor_paper", (bx0 + 0.04, by + 0.012, bz0 + 0.09), (bx1 - 0.04, by + 0.016, bz1 - 0.04), washi)
    for k in range(1, 6):
        z_ = bz0 + 0.09 + (bz1 - 0.04 - bz0 - 0.09) * k / 6
        box("bdoor_k%d" % k, (bx0 + 0.04, by + 0.004, z_ - 0.006), (bx1 - 0.04, by + 0.012, z_ + 0.006), door_h)
    box("bdoor_kv", ((bx0 + bx1) / 2 - 0.006, by + 0.004, bz0 + 0.09), ((bx0 + bx1) / 2 + 0.006, by + 0.012, bz1 - 0.04), door_v)
    # the front door: two sliding panels, wood stiles and rails, horizontal kumiko bars, kasumi pattern glass
    m_glass = kasumi()
    def panel(name, x0, x1, yoff):
        parts = []
        parts.append(box(name + "_l", (x0, yoff, 0.012), (x0 + 0.05, yoff + 0.035, 2.0), door_v, 0.002))
        parts.append(box(name + "_r", (x1 - 0.05, yoff, 0.012), (x1, yoff + 0.035, 2.0), door_v, 0.002))
        parts.append(box(name + "_b", (x0 + 0.05, yoff, 0.012), (x1 - 0.05, yoff + 0.035, 0.10), door_h, 0.002))
        parts.append(box(name + "_t", (x0 + 0.05, yoff, 1.94), (x1 - 0.05, yoff + 0.035, 2.0), door_h, 0.002))
        parts.append(box(name + "_m", (x0 + 0.05, yoff + 0.004, 0.98), (x1 - 0.05, yoff + 0.031, 1.02), door_h, 0.002))
        for k, z_ in enumerate((0.32, 0.54, 0.76, 1.25, 1.48, 1.71)):
            parts.append(box(name + "_k%d" % k, (x0 + 0.05, yoff + 0.008, z_ - 0.007), (x1 - 0.05, yoff + 0.027, z_ + 0.007), door_h, 0.001))
        parts.append(box(name + "_g", (x0 + 0.05, yoff + 0.014, 0.10), (x1 - 0.05, yoff + 0.020, 1.94), m_glass))
        root = bpy.data.objects.new(name, None); bpy.context.scene.collection.objects.link(root)
        for q in parts: q.parent = root
        return root
    P["door_fixed"] = panel("door_fixed", -0.90, 0.02, -0.050)
    P["door"] = panel("door", -0.02, 0.90, -0.010)
    P["door"].location.x = -0.86 * door_open
    # recessed pull plate (hikite) on the inside face and the outside face of the sliding panel
    for yy in (-0.0115, 0.0255):
        k3d.solid_box("handle%+.0f" % (yy * 1000), (0.045, yy, 0.90), (0.068, yy + 0.0015, 1.10), material=alu_dark, bevel=0.0007).parent = P["door"]
    # outside: a porch (concrete), dark garden wall
    concrete = pbr("concrete", "concrete_floor_02", 1.5, val=0.8)
    box("porch", (-1.4, -1.6, -0.10), (1.4, -0.06, -0.02), concrete)
    blk = pbr("block_wall", "concrete_block_wall", 1.6, val=0.6)
    gw = box("garden_wall", (-3.0, -3.9, 0.7), (3.0, -2.3, 0.9), blk); gw.rotation_euler = (math.pi / 2, 0, 0)   # bricks in object xy
    # the porch: grey exterior mortar walls, a cedar soffit under the eaves (seen soft through the glass, sharp when open)
    ext_wall = plaster_wall("ext_mortar", aid="white_plaster_02", size=1.4, tint=(0.86, 0.87, 0.88), val=0.75, sat=0.3, grime=0.6, switch=(9, 9, 9))
    soffit = wood_grain("soffit_wood", "kitchen_wood", 0.5, along="X", rough=(0.5, 0.8), val=1.1, sat=0.8, tint=(1.0, 0.92, 0.82))
    box("porch_wall_L", (-1.5, -1.6, 0.0), (-1.0, -0.05, 2.5), ext_wall)
    box("porch_wall_R", (1.0, -1.6, 0.0), (1.5, -0.05, 2.5), ext_wall)
    box("porch_roof", (-1.5, -1.6, 2.40), (1.5, -0.05, 2.55), soffit)
    # the shoe cabinet: dark wood, two doors with small pulls, a top board with a lip
    box("getabako", (0.55, 0.06, 0.08), (0.90, 1.02, CAB_TOP - 0.025), cab_wood, 0.003)
    box("getabako_top", (0.53, 0.04, CAB_TOP - 0.025), (0.90, 1.04, CAB_TOP), cab_wood, 0.004)
    box("getabako_plinth", (0.57, 0.08, 0.0), (0.90, 1.00, 0.08), mortar)
    box("getabako_seam", (0.5495, 0.545, 0.10), (0.5505, 0.555, CAB_TOP - 0.04), simple("seam", (0.02, 0.012, 0.008), 0.6))
    for yy in (0.50, 0.60):
        box("pull%.2f" % yy, (0.543, yy - 0.004, 0.70), (0.550, yy + 0.004, 0.80), alu_dark, 0.001)
    # the cabinet top: a small ceramic tray for keys, a bud vase with a dry twig (the daruma's place is in front)
    cab_dressing()
    # the wall clock on the left wall, seen when a shot turns to it
    P.update(clock((-0.895, 0.75, 1.85)))
    # umbrella stand by the door (left): a photoscanned clay stand with two furled umbrellas
    P["umbrella_stand"] = umbrella_stand((-0.72, 0.20))
    # the genkan ceiling light (its lamp is made in lights()); the light switch plate by the step
    P.update(ceiling_light())
    plate = simple("switch", (0.82, 0.80, 0.75), rough=0.35, coat=0.15)
    box("switch", (-0.897, 1.345, 1.135), (-0.889, 1.435, 1.285), plate, 0.002)
    for k, zz in enumerate((1.185, 1.235)):
        sw = box("switch_rocker%d" % k, (-0.889, 1.368, zz - 0.02), (-0.884, 1.412, zz + 0.02), plate, 0.0015)
        sw.rotation_euler = (0, 0, 0); sw.rotation_euler[1] = 0.0
    return P


def clock(pos):
    """the wall clock: CC0 Poly Haven photoscan 'wall_clock' (32 cm, worn metal bezel, glass), its own hands re-pivoted
    on code-driven pivots so Wd.set_clock still sets the time. Face toward +X (into the genkan); root local +Z = face."""
    P = {}
    root = bpy.data.objects.new("clock", None); bpy.context.scene.collection.objects.link(root)
    root.location = pos; root.rotation_euler = (0, math.pi / 2, 0)      # local +Z = world +X
    # the root keeps its old frame (shots swing it about its axes and lay it face down); a face frame inside it turns
    # the dial so 12 is up the wall (root local +Y is world +Y; the face frame's +Y is world +Z)
    face = bpy.data.objects.new("clock_face", None); bpy.context.scene.collection.objects.link(face)
    face.parent = root; face.location = (0, 0, 0); face.rotation_euler = (0, 0, math.pi / 2)
    parts = ph_model("wall_clock", ["wall_clock", "wall_clock_hours_hand", "wall_clock_minute_hand", "wall_clock_second_hand"])
    R = Matrix.Rotation(-math.pi / 2, 4, "X")                              # model: face -Y, up +Z  ->  local: face +Z, up +Y
    body = parts["wall_clock"]; body.data.transform(R); body.parent = face; body.location = (0, 0, 0); body.name = "clock_body"
    for key, nm in (("hour", "wall_clock_hours_hand"), ("minute", "wall_clock_minute_hand"), ("second", "wall_clock_second_hand")):
        h = parts[nm]; h.data.transform(R)
        far = max(h.data.vertices, key=lambda v: v.co.x ** 2 + v.co.y ** 2).co
        h.data.transform(Matrix.Rotation(math.atan2(far.x, far.y), 4, "Z"))          # point it at 12
        piv = bpy.data.objects.new(key, None); bpy.context.scene.collection.objects.link(piv)
        piv.parent = face; piv.location = (0, 0, 0); h.parent = piv; h.location = (0, 0, 0); h.name = "clock_" + key + "_hand"
        P[key] = piv
    P["clock"] = root
    return P


def set_clock(P, frame, hh, mm, ss=0.0):
    """key the clock to a time (hours, minutes, seconds) at a frame."""
    m = mm + ss / 60.0; h = (hh % 12) + m / 60.0
    for key, ang in (("hour", h / 12), ("minute", m / 60), ("second", ss / 60)):
        o = P[key]; o.rotation_euler = (0, 0, -ang * 2 * math.pi); o.keyframe_insert("rotation_euler", frame=frame)


# ============================================================================ shoes and slippers
def _shoe_mesh(name, L, Wd, upper_h, toe_h, collar, sole_th, kind):
    """a shoe as a lofted surface: sole outline (foot shape), an upper that rises from the sole edge, open collar."""
    nL, nA = 64, 40
    xs = np.linspace(0, 1, nL)
    # half-width along the foot: narrow heel, wide ball, round toe
    hw = Wd / 2 * (0.62 + 0.38 * np.sin(np.clip(xs * 1.25, 0, 1) * math.pi * 0.5) ** 0.6)
    hw = hw * np.where(xs > 0.82, np.sqrt(np.clip(1 - ((xs - 0.82) / 0.18) ** 2, 0.02, 1)), 1.0)
    hw = hw * np.where(xs < 0.08, np.sqrt(np.clip(1 - ((0.08 - xs) / 0.08) ** 2, 0.05, 1)), 1.0)
    # height of the upper along the foot: counter at the heel, low at the collar, rising over the instep, down to the toe
    hgt = np.interp(xs, [0, 0.06, 0.22, 0.34, 0.55, 0.80, 0.95, 1.0],
                    [collar * 0.85, collar, collar * 0.92, collar * 0.98, upper_h, toe_h * 1.25, toe_h, toe_h * 0.5])
    V = []; F = []
    # rings: for each x, an arch from one sole edge over the top to the other; at the collar (x < 0.38) the top opens
    for i, x in enumerate(xs):
        for j in range(nA):
            a = j / (nA - 1) * math.pi                          # 0 = right edge, pi = left edge
            open_ = x < 0.40
            if open_:
                # walls only: sides rise to hgt, the top is open (the foot hole)
                yy = hw[i] * math.cos(a) * (0.92 if 0.3 < a < math.pi - 0.3 else 1.0)
                zz = sole_th + hgt[i] * min(1.0, math.sin(a) * 2.2)
                if 0.45 < a < math.pi - 0.45: zz = sole_th + hgt[i]; yy = hw[i] * math.cos(a) * 0.95
            else:
                yy = hw[i] * math.cos(a)
                zz = sole_th + hgt[i] * math.sin(a) ** 0.55
            V.append((x * L - L / 2, yy, zz))
    for i in range(nL - 1):
        for j in range(nA - 1):
            if xs[i] < 0.40 and 0.45 < (j / (nA - 1)) * math.pi < math.pi - 0.45: continue     # the opening
            F.append((i * nA + j, i * nA + j + 1, (i + 1) * nA + j + 1, (i + 1) * nA + j))
    upper = k3d.mesh_object(name + "_upper", np.array(V), F, smooth_angle=180)
    sm = upper.modifiers.new("sol", "SOLIDIFY"); sm.thickness = 0.0025
    sub = upper.modifiers.new("sub", "SUBSURF"); sub.levels = 1; sub.render_levels = 2
    # sole: extruded outline
    ring = [(xs[i] * L - L / 2, hw[i] * 1.04) for i in range(nL)] + [(xs[i] * L - L / 2, -hw[i] * 1.04) for i in range(nL - 1, -1, -1)]
    n = len(ring)
    Vs = [(x, y, 0.0) for x, y in ring] + [(x, y, sole_th) for x, y in ring]
    Fs = [(k, (k + 1) % n, n + (k + 1) % n, n + k) for k in range(n)]
    Fs.append(tuple(range(n - 1, -1, -1))); Fs.append(tuple(range(n, 2 * n)))
    sole = k3d.mesh_object(name + "_sole", np.array(Vs), Fs, smooth_angle=30)
    bv = sole.modifiers.new("bev", "BEVEL"); bv.width = 0.002; bv.segments = 2
    root = bpy.data.objects.new(name, None); bpy.context.scene.collection.objects.link(root)
    upper.parent = root; sole.parent = root
    return root, upper, sole


SHOE_KINDS = {
    # name: (length, width, upper height, toe height, collar height, sole, upper material, sole material, stripe)
    "leather":  (0.285, 0.105, 0.065, 0.040, 0.045, 0.022, ((0.055, 0.030, 0.018), 0.28, 0.6), ((0.03, 0.025, 0.02), 0.6), None),
    "pumps":    (0.235, 0.080, 0.030, 0.028, 0.040, 0.010, ((0.02, 0.02, 0.025), 0.25, 0.7), ((0.02, 0.02, 0.02), 0.5), None),
    "sneaker":  (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, ((0.86, 0.85, 0.82), 0.65, 0.0), ((0.70, 0.68, 0.64), 0.7), (0.62, 0.05, 0.04)),
    "loafer":   (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, ((0.04, 0.025, 0.02), 0.3, 0.5), ((0.03, 0.025, 0.02), 0.6), None),
}


def shoe(name, kind="sneaker", size_cm=19.0, loc=(0, 0, 0), yaw=0.0, mud=0.0, tilt=(0.0, 0.0)):
    """a single shoe. size_cm = foot length. Toes point along +X of the shoe; yaw turns it on the floor."""
    L = size_cm / 100 * 1.08
    if kind == "leather": L, Wd, uh, th, ch, so = SHOE_KINDS["leather"][:6]; L = size_cm / 100 * 1.10
    Wd = L * 0.37; uh = L * 0.25; th = L * 0.14; ch = L * 0.17; so = L * 0.075
    if kind == "leather": uh = L * 0.22; th = L * 0.13; ch = L * 0.15; so = L * 0.07
    if kind == "pumps": uh = L * 0.12; th = L * 0.11; ch = L * 0.16; so = L * 0.04; Wd = L * 0.33
    if kind == "loafer": uh = L * 0.20; th = L * 0.12; ch = L * 0.14; so = L * 0.065
    root, upper, sole = _shoe_mesh(name, L, Wd, uh, th, ch, so, kind)
    (uc, ur, ucoat), (sc, sr), stripe = SHOE_KINDS[kind][6], SHOE_KINDS[kind][7], SHOE_KINDS[kind][8]
    m, nt = mat(name + "_upper_m"); p, _ = principled(nt)
    base_c = (*uc, 1)
    if stripe:
        # a red stripe swept along the side (the thread a viewer follows across thirty years)
        tc = node(nt, "ShaderNodeTexCoord"); sep = node(nt, "ShaderNodeSeparateXYZ")
        link(nt, tc.outputs["Object"], sep.inputs[0])
        zrel = math_node(nt, "DIVIDE", sep.outputs[2], L)
        xrel = math_node(nt, "DIVIDE", sep.outputs[0], L)
        band = math_node(nt, "SUBTRACT", zrel, math_node(nt, "ADD", math_node(nt, "MULTIPLY", xrel, -0.18), 0.135))
        band = math_node(nt, "LESS_THAN", math_node(nt, "ABSOLUTE", band), 0.022)
        side = math_node(nt, "GREATER_THAN", math_node(nt, "ABSOLUTE", sep.outputs[1]), Wd * 0.30)
        sm_ = math_node(nt, "MULTIPLY", band, side)
        c = mix_rgb(nt, sm_, base_c, (*stripe, 1))
    else:
        c = base_c
    if mud > 0:
        tc2 = node(nt, "ShaderNodeTexCoord"); nz = node(nt, "ShaderNodeTexNoise", Scale=60.0, Detail=6.0)
        link(nt, tc2.outputs["Object"], nz.inputs["Vector"])
        sep2 = node(nt, "ShaderNodeSeparateXYZ"); link(nt, tc2.outputs["Object"], sep2.inputs[0])
        low = math_node(nt, "LESS_THAN", math_node(nt, "ADD", sep2.outputs[2], math_node(nt, "MULTIPLY", nz.outputs[0], 0.02)), L * 0.11)
        c = mix_rgb(nt, math_node(nt, "MULTIPLY", low, mud), c, (0.20, 0.15, 0.10, 1))
    if isinstance(c, tuple): p.inputs["Base Color"].default_value = c
    else: link(nt, c, p.inputs["Base Color"])
    p.inputs["Roughness"].default_value = ur; p.inputs["Coat Weight"].default_value = ucoat
    if kind == "sneaker":
        p.inputs["Sheen Weight"].default_value = 0.3
    upper.data.materials.append(m)
    sole.data.materials.append(simple(name + "_sole_m", sc, sr))
    root.location = loc; root.rotation_euler = (tilt[0], tilt[1], yaw)
    return root


def pair(name, kind, size_cm, loc, yaw, gap=None, mud=0.0, splay=0.06):
    """a pair side by side, toes along yaw. gap = centre distance."""
    gap = gap or size_cm / 100 * 0.48
    nx, ny = -math.sin(yaw), math.cos(yaw)
    a = shoe(name + "_L", kind, size_cm, (loc[0] + nx * gap / 2, loc[1] + ny * gap / 2, loc[2]), yaw + splay, mud)
    b = shoe(name + "_R", kind, size_cm, (loc[0] - nx * gap / 2, loc[1] - ny * gap / 2, loc[2]), yaw - splay, mud)
    root = bpy.data.objects.new(name, None); bpy.context.scene.collection.objects.link(root)
    for s in (a, b):
        s.parent = root
    return root


def mb_sole(name, col):
    m, nt = mat(name + "_sole"); p, _ = principled(nt)
    p.inputs["Base Color"].default_value = (*col, 1); p.inputs["Roughness"].default_value = 0.85; p.inputs["Sheen Weight"].default_value = 0.25
    tc = node(nt, "ShaderNodeTexCoord"); nz = node(nt, "ShaderNodeTexNoise", Scale=1200.0, Detail=2.0)
    link(nt, tc.outputs["Object"], nz.inputs["Vector"])
    bp = node(nt, "ShaderNodeBump"); bp.inputs["Strength"].default_value = 0.4; bp.inputs["Distance"].default_value = 0.0004
    link(nt, nz.outputs[0], bp.inputs["Height"]); link(nt, bp.outputs[0], p.inputs["Normal"])
    return m


def slipper(name, color=(0.020, 0.028, 0.065), L=0.27, Wd=0.105, loc=(0, 0, 0), yaw=0.0, dust=0.0, sole=None):
    n = 64; tt = np.linspace(0, 2 * math.pi, n, endpoint=False)
    ex = 2.6
    cx = np.sign(np.cos(tt)) * np.abs(np.cos(tt)) ** (2 / ex) * L / 2
    cy = np.sign(np.sin(tt)) * np.abs(np.sin(tt)) ** (2 / ex) * Wd / 2 * (1 + 0.16 * cx / (L / 2))
    th_ = 0.016 * L / 0.27
    Vs = [(x, y, 0.0) for x, y in zip(cx, cy)] + [(x, y, th_) for x, y in zip(cx, cy)] + [(0, 0, 0), (0, 0, th_)]
    Fs = [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)]
    Fs += [((i + 1) % n, i, 2 * n) for i in range(n)] + [(n + i, n + (i + 1) % n, 2 * n + 1) for i in range(n)]
    cc = tuple(c * (1 - dust) + 0.16 * dust for c in color)
    sole = sole or tuple(c * 0.8 for c in cc)
    so = k3d.mesh_object(name, np.array(Vs), Fs, smooth_angle=40, material=mb_sole(name, sole))
    b = so.modifiers.new("bev", "BEVEL"); b.width = 0.004; b.segments = 3
    nu, nv = 24, 16
    xs = np.linspace(L * 0.02, L * 0.40, nu); Vb = []
    ordr = np.argsort(cx)
    for x in xs:
        hw = np.interp(x, cx[ordr], np.abs(cy)[ordr]) * 0.98 + 0.002
        hgt = 0.035 * L / 0.27 * (1 - ((x - L * 0.02) / (L * 0.42)) ** 3 * 0.55)
        for v in np.linspace(0, math.pi, nv):
            Vb.append((x, -hw * math.cos(v), th_ + hgt * math.sin(v) ** 0.8))
    Fb = [(i * nv + j, i * nv + j + 1, (i + 1) * nv + j + 1, (i + 1) * nv + j) for i in range(nu - 1) for j in range(nv - 1)]
    mb, ntb = mat(name + "_velour"); pb, _ = principled(ntb)
    pb.inputs["Base Color"].default_value = (*cc, 1); pb.inputs["Roughness"].default_value = 0.9
    pb.inputs["Sheen Weight"].default_value = 0.10; pb.inputs["Sheen Roughness"].default_value = 0.5
    tcb = node(ntb, "ShaderNodeTexCoord"); nzb = node(ntb, "ShaderNodeTexNoise", Scale=900.0, Detail=3.0)
    link(ntb, tcb.outputs["Object"], nzb.inputs["Vector"])
    bpb = node(ntb, "ShaderNodeBump"); bpb.inputs["Strength"].default_value = 0.35; bpb.inputs["Distance"].default_value = 0.0004
    link(ntb, nzb.outputs[0], bpb.inputs["Height"]); link(ntb, bpb.outputs[0], pb.inputs["Normal"])
    bo = k3d.mesh_object(name + "_band", np.array(Vb), Fb, smooth_angle=180, material=mb)
    sm = bo.modifiers.new("sol", "SOLIDIFY"); sm.thickness = 0.006
    bo.parent = so
    so.location = loc; so.rotation_euler = (0, 0, yaw)
    return so


def slipper_pair(name, color, loc, yaw=math.pi / 2, L=0.27, dust=0.0, gap=None):
    gap = gap or L * 0.42
    nx, ny = -math.sin(yaw), math.cos(yaw)
    a = slipper(name + "_L", color, L, L * 0.39, (loc[0] + nx * gap / 2, loc[1] + ny * gap / 2, loc[2]), yaw + 0.03, dust)
    b = slipper(name + "_R", color, L, L * 0.39, (loc[0] - nx * gap / 2, loc[1] - ny * gap / 2, loc[2]), yaw - 0.03, dust)
    root = bpy.data.objects.new(name, None); bpy.context.scene.collection.objects.link(root)
    a.parent = root; b.parent = root
    return root


# ============================================================================ people: shadows only
def mannequin(name="person", height=1.75):
    """an invisible body (camera never sees it) that throws the person's shadow on the frosted glass and the floor."""
    parts = []
    s = height / 1.75
    def cap(r, z0, z1, x=0.0, y=0.0):
        bpy.ops.mesh.primitive_cylinder_add(vertices=16, radius=r * s, depth=(z1 - z0) * s, location=(x * s, y * s, (z0 + z1) / 2 * s))
        o = bpy.context.active_object; parts.append(o); return o
    torso = cap(0.17, 0.95, 1.48); torso.scale = (1.0, 0.62, 1.0)
    bpy.ops.mesh.primitive_uv_sphere_add(segments=16, ring_count=10, radius=0.11 * s, location=(0, 0, 1.62 * s)); parts.append(bpy.context.active_object)
    legL = cap(0.07, 0.15, 0.95, x=0.0, y=-0.09); legR = cap(0.07, 0.15, 0.95, x=0.0, y=0.09)   # above the shoe tops: a leg inside a shoe shades its upper black
    armL = cap(0.045, 0.85, 1.42, y=-0.22); armR = cap(0.045, 0.85, 1.42, y=0.22)
    bpy.ops.mesh.primitive_cube_add(size=1, location=(0.0, 0.25 * s, 0.68 * s))
    bag = bpy.context.active_object; bag.scale = (0.40 * s, 0.10 * s, 0.30 * s); parts.append(bag)
    root = bpy.data.objects.new(name, None); bpy.context.scene.collection.objects.link(root)
    for o in parts:
        o.parent = root
        o.visible_camera = False; o.visible_glossy = False; o.visible_diffuse = True; o.visible_transmission = True
    return root, {"legL": legL, "legR": legR, "armL": armL, "armR": armR}


def back_room_glow(P):
    """open the back wall behind the paper door into a small dark room and make the washi translucent, so a lamp in
    that room shows whatever stands between it and the paper as a silhouette."""
    bx0, bx1, bz1 = -0.55, 0.25, STEP_Z + 1.80
    wb = bpy.data.objects.get("wall_back")
    if wb: bpy.data.objects.remove(wb, do_unlink=True)
    wall = bpy.data.materials.get("wall") or simple("room_wall", (0.5, 0.45, 0.4), rough=0.9)
    dark = simple("room_dark", (0.20, 0.17, 0.14), rough=0.9)
    box("wall_back_L", (-1.0, 3.2, 0.0), (bx0 - 0.03, 3.3, 2.45), wall)
    box("wall_back_R", (bx1 + 0.03, 3.2, 0.0), (1.0, 3.3, 2.45), wall)
    box("wall_back_T", (bx0 - 0.03, 3.2, bz1 + 0.04), (bx1 + 0.03, 3.3, 2.45), wall)
    box("room_floor", (-1.0, 3.2, STEP_Z - 0.03), (1.0, 4.8, STEP_Z - 0.0005), dark)
    box("room_back", (-1.0, 4.8, 0.0), (1.0, 4.9, 2.45), dark)
    box("room_L", (-1.1, 3.2, 0.0), (-1.0, 4.9, 2.45), dark); box("room_R", (1.0, 3.2, 0.0), (1.1, 4.9, 2.45), dark)
    box("room_ceil", (-1.1, 3.2, 2.40), (1.1, 4.9, 2.50), dark)
    fr = bpy.data.objects.get("bdoor_frame")              # a solid board behind the paper: keep only its edges
    if fr:
        fm_ = fr.active_material; bpy.data.objects.remove(fr, do_unlink=True)
        for nm, lo, hi in (("bdoor_frame_L", (bx0 - 0.03, 3.19, STEP_Z), (bx0, 3.2, bz1 + 0.04)), ("bdoor_frame_R", (bx1, 3.19, STEP_Z), (bx1 + 0.03, 3.2, bz1 + 0.04)),
                           ("bdoor_frame_T", (bx0 - 0.03, 3.19, bz1), (bx1 + 0.03, 3.2, bz1 + 0.04))):
            box(nm, lo, hi, fm_)
    pa = bpy.data.objects.get("bdoor_paper")
    if pa:
        m, nt = mat("washi_lit"); out = node(nt, "ShaderNodeOutputMaterial")
        df = node(nt, "ShaderNodeBsdfDiffuse"); df.inputs["Color"].default_value = (0.86, 0.82, 0.74, 1)
        tr = node(nt, "ShaderNodeBsdfTranslucent"); tr.inputs["Color"].default_value = (0.95, 0.88, 0.76, 1)
        mx = node(nt, "ShaderNodeMixShader"); mx.inputs[0].default_value = 0.55
        link(nt, df.outputs[0], mx.inputs[1]); link(nt, tr.outputs[0], mx.inputs[2]); link(nt, mx.outputs[0], out.inputs[0])
        pa.data.materials.clear(); pa.data.materials.append(m)


FIG_DEBUG = [False]


def figure_sil(name, scale=1.0, loc=(0, 0, 0), flip=False):
    """an invisible kneeling (seiza) person in profile, facing local +x (-x when flipped): two cut-out cards in the x-z
    plane, the lower body and the upper body, drawn by tools/gen_sil.py. Only the shadow they throw is ever seen.
    Returns (root, upper): upper pivots at the hip; key upper.rotation_euler y to lean forward (positive) or back."""
    meta = json.loads((TEX / "sil.json").read_text())[name]
    root = bpy.data.objects.new(name, None); bpy.context.scene.collection.objects.link(root)
    root.location = loc; root.scale = (-scale if flip else scale, scale, scale)
    hx, hz = meta["hip"]
    upper = bpy.data.objects.new(name + "_upper", None); bpy.context.scene.collection.objects.link(upper)
    upper.parent = root; upper.location = (hx, 0.0, hz)
    parts = [("lo", root, (0.0, 0.0)), ("up", upper, (hx, hz))]
    if "uarm" in meta:                         # the near arm: upper arm at the shoulder, forearm at the elbow (negative y raises)
        sx, sz = meta["sh"]; ex, ez = meta["el"]
        ua = bpy.data.objects.new(name + "_uarm", None); bpy.context.scene.collection.objects.link(ua)
        ua.parent = upper; ua.location = (sx - hx, -0.001, sz - hz)
        fa = bpy.data.objects.new(name + "_farm", None); bpy.context.scene.collection.objects.link(fa)
        fa.parent = ua; fa.location = (ex - sx, -0.001, ez - sz)
        parts += [("uarm", ua, (sx, sz)), ("farm", fa, (ex, ez))]
    for part, parent, off in parts:
        b = meta[part]
        x0, x1, z0, z1 = b["x0"] - off[0], b["x1"] - off[0], b["z0"] - off[1], b["z1"] - off[1]
        me = bpy.data.meshes.new("sil_%s_%s" % (name, part))
        me.from_pydata([(x0, 0, z0), (x1, 0, z0), (x1, 0, z1), (x0, 0, z1)], [], [(0, 1, 2, 3)])
        uv = me.uv_layers.new()
        for li, (u, v) in enumerate(((0, 0), (1, 0), (1, 1), (0, 1))): uv.data[li].uv = (u, v)
        o = bpy.data.objects.new(me.name, me); bpy.context.scene.collection.objects.link(o); o.parent = parent
        m = bpy.data.materials.new(me.name); m.use_nodes = True; nt = m.node_tree; nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial"); mix = nt.nodes.new("ShaderNodeMixShader")
        tr = nt.nodes.new("ShaderNodeBsdfTransparent"); df = nt.nodes.new("ShaderNodeBsdfDiffuse")
        df.inputs["Color"].default_value = (0.02, 0.02, 0.02, 1.0)
        tx = nt.nodes.new("ShaderNodeTexImage"); tx.image = bpy.data.images.load(str(TEX / ("sil_%s_%s.png" % (name, part))))
        tx.image.colorspace_settings.name = "Non-Color"; tx.extension = "CLIP"
        nt.links.new(tx.outputs["Color"], mix.inputs["Fac"]); nt.links.new(tr.outputs[0], mix.inputs[1])
        nt.links.new(df.outputs[0], mix.inputs[2]); nt.links.new(mix.outputs[0], out.inputs["Surface"])
        o.data.materials.append(m)
        o.visible_camera = FIG_DEBUG[0]; o.visible_glossy = False
    return root, upper


def walk_keys(root, limbs, path, start, speed=1.1, step=0.65, fps=24, stop_at=None):
    """walk root along a polyline path (xy) from frame start; legs and arms swing; returns the frame it arrives."""
    P = np.array(path, float); seg = np.linalg.norm(np.diff(P, axis=0), axis=1); Ltot = seg.sum()
    n = int(Ltot / speed * fps) + 1
    cum = np.concatenate([[0], np.cumsum(seg)])
    for k in range(n + 1):
        d = min(Ltot, k / fps * speed)
        i = min(len(seg) - 1, np.searchsorted(cum, d, side="right") - 1)
        u = (d - cum[i]) / max(seg[i], 1e-9)
        xy = P[i] + (P[i + 1] - P[i]) * u
        yaw = math.atan2(*(P[i + 1] - P[i])[::-1])
        f = start + k
        root.location = (xy[0], xy[1], 0.012 * abs(math.sin(d / step * math.pi)))
        root.rotation_euler = (0, 0, yaw)
        root.keyframe_insert("location", frame=f); root.keyframe_insert("rotation_euler", frame=f)
        ph = math.sin(d / step * math.pi)
        for key, sgn in (("legL", 1), ("legR", -1), ("armL", -0.6), ("armR", 0.6)):
            o = limbs[key]; o.rotation_euler = (0, sgn * 0.45 * ph, 0); o.keyframe_insert("rotation_euler", frame=f)
    return start + n


# ============================================================================ lights of each era
def point(name, pos, power, radius=0.05, color=(1, 1, 1), camera=False):
    L = bpy.data.lights.new(name, "POINT"); L.energy = power; L.color = color[:3]; L.shadow_soft_size = radius
    o = bpy.data.objects.new(name, L); bpy.context.scene.collection.objects.link(o)
    o.location = pos; o.visible_camera = camera
    return o


def lights(era, door_open=0.0):
    """era: 'night' (moon through the glass, house dark), 'evening' (the 7:10 porch lamp outside, the hall dim
    and warm from the house), 'noon' (a sun patch through the glass and the transom), 'morning' (soft paper-white),
    'dark' (power out: only moonlight). Returns the lights dict."""
    L = {}
    w = bpy.context.scene.world
    if era in ("night", "dark"):
        L["moon"] = k3d.light("moon", (0.3, -2.4, 2.6), (0.0, 0.8, 0.0), 120.0 if era == "night" else 70.0, kind="AREA",
                              size=(2.0, 2.0), color=(0.42, 0.55, 0.95))
        if era == "night":
            L["house"] = k3d.light("house_glow", (0.0, 2.6, 1.6), (0.0, 0.0, 0.6), 18.0, kind="AREA", size=(1.2, 1.0), color=(1.0, 0.72, 0.45))
    if era == "evening":
        # the porch lamp: a hard amber bulb under the porch roof, out beyond the door (the father's light: it is behind
        # him as he comes up the path, so his shadow lands on the glass, then floods in when the door slides);
        # deep blue dusk outside; inside only a warm slit from the living-room door, far back on the left
        L["porch"] = k3d.light("porch", (0.45, -1.42, 2.26), (0.45, -1.30, 0.0), 300.0, kind="SPOT", cone=150, blend=0.35,
                               radius=0.035, color=(1.0, 0.52, 0.20))
        L["dusk"] = k3d.light("dusk", (0.0, -3.5, 3.0), (0.0, 0.0, 0.5), 60.0, kind="AREA", size=(4, 2), color=(0.22, 0.32, 0.85))
        L["house"] = k3d.light("house_glow", (-0.86, 2.3, 1.0), (0.5, 2.2, 0.4), 22.0, kind="AREA", size=(0.05, 1.9), color=(1.0, 0.70, 0.42), spread=45)
        L["house2"] = k3d.light("house_bounce", (0.0, 3.1, 1.6), (0.0, 0.5, 0.6), 3.0, kind="AREA", size=(1.4, 1.0), color=(1.0, 0.80, 0.60))
    # the genkan ceiling light: the warm key of the evening (a soft top-down pool on the getabako top and the tile,
    # falling off to the walls); off in the other eras, its shade then only catches what light there is
    if era == "evening":
        L["ceiling"] = k3d.light("ceiling_lamp", (0.10, 0.60, 2.40 - 0.106), (0.10, 0.60, 0.0), 12.0, kind="AREA", size=(0.30, 0.30),
                                 color=(1.0, 0.76, 0.52), glossy=False)
        sh = bpy.data.materials.get("lampshade")
        if sh is not None and "glow" in sh.node_tree.nodes:
            fc = sh.node_tree.nodes["glow"].outputs[0].driver_add("default_value"); dv = fc.driver; dv.type = "SCRIPTED"
            v = dv.variables.new(); v.name = "e"; v.type = "SINGLE_PROP"; v.targets[0].id_type = "LIGHT"
            v.targets[0].id = L["ceiling"].data; v.targets[0].data_path = "energy"
            dv.expression = "e * 0.55"
    if era == "noon":
        L["sun"] = k3d.sun(direction=(0.25, 0.9, -0.55), strength=4.5, angle=0.8, color=(1.0, 0.93, 0.82))
        L["sky"] = k3d.light("sky", (0.0, -1.5, 2.2), (0.0, 0.8, 0.5), 140.0, kind="AREA", size=(2.2, 1.6), color=(0.75, 0.85, 1.0))
    if era == "morning":
        L["sky"] = k3d.light("sky", (0.0, -1.2, 1.8), (0.0, 0.8, 0.4), 220.0, kind="AREA", size=(2.0, 2.0), color=(0.92, 0.95, 1.0))
        L["house"] = k3d.light("house_glow", (0.0, 2.8, 1.8), (0.0, 0.5, 0.5), 30.0, kind="AREA", size=(1.4, 1.2), color=(1.0, 0.92, 0.80))
    return L


def exterior(era="evening"):
    """what is seen through the open door (and, softened, through its kasumi glass): a dusk sky backdrop with a warm
    horizon, a hedge over the garden wall, two lit neighbour windows far off, a utility pole with its street lamp (lit in
    the evening and night eras), the porch plant."""
    m, nt = mat("sky_backdrop"); out = node(nt, "ShaderNodeOutputMaterial"); em = node(nt, "ShaderNodeEmission")
    tc = node(nt, "ShaderNodeTexCoord"); sep = node(nt, "ShaderNodeSeparateXYZ"); link(nt, tc.outputs["Generated"], sep.inputs[0])
    ramp = node(nt, "ShaderNodeValToRGB"); link(nt, sep.outputs[2], ramp.inputs[0])
    cr = ramp.color_ramp
    cr.elements[0].position = 0.0; cr.elements[0].color = (0.10, 0.05, 0.03, 1)
    cr.elements[1].position = 0.75; cr.elements[1].color = (0.006, 0.010, 0.035, 1)
    e = cr.elements.new(0.30); e.color = (0.05, 0.05, 0.10, 1)
    link(nt, ramp.outputs[0], em.inputs["Color"]); em.inputs["Strength"].default_value = 1.0
    link(nt, em.outputs[0], out.inputs[0])
    sky = box("sky", (-7, -6.0, -1.0), (7, -5.9, 6.0), m); sky.visible_shadow = False
    sky.visible_diffuse = False
    hedge, hnt = mat("hedge"); hp, _ = principled(hnt)
    hc = node(hnt, "ShaderNodeTexCoord"); hv = node(hnt, "ShaderNodeTexVoronoi"); hv.inputs["Scale"].default_value = 30.0
    link(hnt, hc.outputs["Object"], hv.inputs["Vector"])
    link(hnt, mix_rgb(hnt, hv.outputs["Distance"], (0.006, 0.012, 0.005, 1), (0.03, 0.05, 0.02, 1)), hp.inputs["Base Color"])
    hp.inputs["Roughness"].default_value = 0.8
    hb = node(hnt, "ShaderNodeBump"); hb.inputs["Strength"].default_value = 1.0; hb.inputs["Distance"].default_value = 0.03
    link(hnt, hv.outputs["Distance"], hb.inputs["Height"]); link(hnt, hb.outputs[0], hp.inputs["Normal"])
    box("hedge", (-3.0, -3.25, 1.55), (3.0, -2.75, 2.25), hedge, bevel=0.15)
    win = simple("neighbour_win", (0, 0, 0)); wp = next(n for n in win.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    wp.inputs["Emission Color"].default_value = (1.0, 0.72, 0.42, 1); wp.inputs["Emission Strength"].default_value = 2.5
    for x0 in (-2.2, 1.6):
        w_ = box("nwin%.1f" % x0, (x0, -5.85, 2.3), (x0 + 0.7, -5.80, 2.8), win); w_.visible_shadow = False
    # the street beyond the garden wall: a concrete utility pole carrying a street lamp (lit after dusk), and the potted
    # aspidistra on the porch; through the kasumi glass these are the soft shapes and the one cool light outside
    pole_m = pbr("pole_concrete", "concrete_floor_02", 0.8, val=0.75, sat=0.5)
    lathe("util_pole", [(0.0, 0.0), (0.17, 0.0), (0.12, 8.5), (0.0, 8.5)], (1.55, -4.9, 0.0), n=24, material=pole_m, smooth=True)
    steel = simple("lamp_arm", (0.30, 0.31, 0.32), rough=0.45, metal=1.0)
    arm = box("lamp_arm", (0.62, -4.93, 3.86), (1.45, -4.87, 3.92), steel)
    box("lamp_head", (0.45, -4.98, 3.80), (0.80, -4.82, 3.90), steel, bevel=0.01)
    lit = era in ("evening", "night")
    lm = simple("street_lamp_lens", (0.9, 0.92, 0.95), rough=0.2)
    lp_ = next(n for n in lm.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    lp_.inputs["Emission Color"].default_value = (0.82, 0.90, 1.0, 1); lp_.inputs["Emission Strength"].default_value = 120.0 if lit else 0.0
    box("lamp_lens", (0.47, -4.96, 3.785), (0.78, -4.84, 3.80), lm)
    if lit:
        point("street_lamp", (0.62, -4.90, 3.74), 120.0, radius=0.06, color=(0.82, 0.90, 1.0))
    # wires off the pole top
    for k, (dz, sag) in enumerate(((7.9, 0.5), (7.6, 0.6), (7.3, 0.45))):
        cu = bpy.data.curves.new("wire%d" % k, "CURVE"); cu.dimensions = "3D"; cu.bevel_depth = 0.008
        sp = cu.splines.new("BEZIER"); pts = [(-7.0, -5.3, dz - 0.3), (1.55, -4.9, dz - sag), (7.0, -4.6, dz - 0.2)]
        sp.bezier_points.add(2)
        for b, p_ in zip(sp.bezier_points, pts): b.co = p_; b.handle_left_type = b.handle_right_type = "AUTO"
        wo = bpy.data.objects.new("wire%d" % k, cu); bpy.context.scene.collection.objects.link(wo); wo.data.materials.append(simple("wire", (0.02, 0.02, 0.02), 0.5))
    porch_plant(loc=(-0.55, -0.42, 0.0))
    o2 = porch_plant(loc=(0.80, -1.05, 0.0), seed=9, n=30, h=0.8); o2.name = "plant_leaves_2"


def porch_plant(loc=(0.35, -0.40, 0.0), seed=4, n=46, h=1.05):
    """a potted aspidistra on the porch: long strap leaves on stems from a glazed pot. Seen through the frosted door
    only as soft leaf shadows when the moon or porch lamp is behind it."""
    g = np.random.default_rng(seed)
    pot_m = simple("plant_pot", (0.05, 0.045, 0.04), rough=0.35, coat=0.3)
    leaf_m = simple("plant_leaf", (0.02, 0.05, 0.015), rough=0.55)
    pot = k3d.solid_box("plant_pot", (loc[0] - 0.13, loc[1] - 0.13, 0.0), (loc[0] + 0.13, loc[1] + 0.13, 0.30), material=pot_m, bevel=0.03)
    V, F = [], []
    for i in range(n):
        az = g.uniform(0, 2 * math.pi); lean = g.uniform(0.15, 0.75); L = h * g.uniform(0.55, 1.0)
        stem = L * g.uniform(0.25, 0.4); W = g.uniform(0.045, 0.075)
        d = np.array([math.cos(az) * math.sin(lean), math.sin(az) * math.sin(lean), math.cos(lean)])
        side = np.cross(d, [0, 0, 1.0]); side /= np.linalg.norm(side) + 1e-9
        base = np.array([loc[0], loc[1], 0.28]) + g.normal(0, 0.03, 3) * [1, 1, 0]
        droop = g.uniform(0.1, 0.5); twist = g.uniform(-0.6, 0.6)
        k = 12
        for j in range(k + 1):
            t = j / k
            p = base + d * (stem + (L - stem) * t) + np.array([0, 0, -droop * (L - stem) * t ** 2])
            if t == 0: p = base + d * stem
            w = W * math.sin(math.pi * min(1.0, 0.12 + 0.88 * t)) ** 0.8 * (1 - 0.15 * t)
            sd = side * math.cos(twist * t) + np.array([0, 0, 1.0]) * math.sin(twist * t) * 0.3
            V += [tuple(p - sd * w / 2), tuple(p + sd * w / 2)]
            if j: b = len(V) - 4; F.append((b, b + 1, b + 3, b + 2))
    o = k3d.mesh_object("plant_leaves", np.array(V), F, smooth_angle=180)
    o.data.materials.append(leaf_m)
    return o


def dust_motes(n=120, box_lo=(-0.6, 0.0, 0.2), box_hi=(0.9, 1.1, 1.6), frames=(1, 96), seed=3, radius=0.0006, fps=24):
    m = simple("dust", (0.9, 0.88, 0.85), rough=1.0)
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=1, radius=radius)
    src = bpy.context.active_object; src.data.materials.append(m)
    lo, hi = np.array(box_lo), np.array(box_hi)
    out = []
    for k in range(n):
        g = np.random.default_rng(seed * 1000 + k)
        o = src.copy(); bpy.context.scene.collection.objects.link(o)
        p0 = lo + (hi - lo) * g.random(3); vel = g.normal(0, 0.004, 3); vel[2] -= 0.002; ph = g.uniform(0, 6.28)
        for f in range(frames[0], frames[1] + 1, 6):
            t = (f - frames[0]) / fps
            o.location = p0 + vel * t + 0.006 * np.array([math.sin(t * 0.7 + ph), math.cos(t * 0.6 + ph), 0.5 * math.sin(t * 0.5 + ph)])
            o.keyframe_insert("location", frame=f)
        out.append(o)
    src.location = (9, 9, -9)
    return out


def kage_stage(lamp=260.0, color=(1.0, 0.70, 0.40), lamp_pos=(0.0, 4.75, 1.35), radius=0.025):
    """the back of the hall as one wide shoji (two paper panels, sparse kumiko) lit from the room behind by one bare
    lamp: the family's shadow theatre. Puppets (lib/kage.py) stand between the lamp and the paper. Returns
    {"lamp": light, "floor": z of the stage floor (the bottom rail), "plane": y of the paper}."""
    for o in [o for o in bpy.data.objects if o.name.startswith("bdoor") or o.name in ("wall_back",)]:
        bpy.data.objects.remove(o, do_unlink=True)
    Z0, Z1, BY = STEP_Z, STEP_Z + 1.86, 3.18
    wood = bpy.data.materials["door_wood_v"]; woodh = bpy.data.materials["door_wood_h"]; wall = bpy.data.materials["plaster"]
    box("shoji_top_wall", (-1.0, 3.2, Z1 + 0.04), (1.0, 3.3, 2.45), wall)
    m, nt = mat("washi_lit"); out = node(nt, "ShaderNodeOutputMaterial")
    df = node(nt, "ShaderNodeBsdfDiffuse"); df.inputs["Color"].default_value = (0.80, 0.74, 0.62, 1)
    tr = node(nt, "ShaderNodeBsdfTranslucent"); tr.inputs["Color"].default_value = (0.98, 0.86, 0.66, 1)
    mx = node(nt, "ShaderNodeMixShader"); mx.inputs[0].default_value = 0.6
    link(nt, df.outputs[0], mx.inputs[1]); link(nt, tr.outputs[0], mx.inputs[2]); link(nt, mx.outputs[0], out.inputs[0])
    # the paper itself: cloudy pulp and long kozo fibres, seen when the lamp is behind it
    tc = node(nt, "ShaderNodeTexCoord")
    n1 = node(nt, "ShaderNodeTexNoise"); n1.inputs["Scale"].default_value = 9.0; n1.inputs["Detail"].default_value = 8.0; n1.inputs["Roughness"].default_value = 0.62
    n2 = node(nt, "ShaderNodeTexNoise"); n2.inputs["Scale"].default_value = 60.0; n2.inputs["Detail"].default_value = 4.0; n2.inputs["Distortion"].default_value = 6.0
    link(nt, tc.outputs["Object"], n1.inputs["Vector"]); link(nt, tc.outputs["Object"], n2.inputs["Vector"])
    r1 = node(nt, "ShaderNodeValToRGB"); r1.color_ramp.elements[0].position = 0.3; r1.color_ramp.elements[0].color = (0.80, 0.80, 0.80, 1); r1.color_ramp.elements[1].position = 0.7; r1.color_ramp.elements[1].color = (1.08, 1.08, 1.08, 1)
    r2 = node(nt, "ShaderNodeValToRGB"); r2.color_ramp.elements[0].position = 0.46; r2.color_ramp.elements[0].color = (1.0, 1.0, 1.0, 1); r2.color_ramp.elements[1].position = 0.54; r2.color_ramp.elements[1].color = (0.82, 0.80, 0.76, 1)
    link(nt, n1.outputs["Fac"], r1.inputs["Fac"]); link(nt, n2.outputs["Fac"], r2.inputs["Fac"])
    m1 = node(nt, "ShaderNodeMixRGB"); m1.blend_type = "MULTIPLY"; m1.inputs[0].default_value = 1.0; m1.inputs[1].default_value = (0.98, 0.86, 0.66, 1)
    link(nt, r1.outputs["Color"], m1.inputs[2])
    m2 = node(nt, "ShaderNodeMixRGB"); m2.blend_type = "MULTIPLY"; m2.inputs[0].default_value = 1.0
    link(nt, m1.outputs[0], m2.inputs[1]); link(nt, r2.outputs["Color"], m2.inputs[2]); link(nt, m2.outputs[0], tr.inputs["Color"])
    xs = [-0.88, 0.0, 0.88]
    for i in range(2):
        x0, x1 = xs[i], xs[i + 1]; yo = BY + (0.0 if i % 2 == 0 else 0.03)
        box("sj%d_l" % i, (x0, yo, Z0), (x0 + 0.03, yo + 0.03, Z1), wood, 0.001); box("sj%d_r" % i, (x1 - 0.03, yo, Z0), (x1, yo + 0.03, Z1), wood, 0.001)
        box("sj%d_b" % i, (x0, yo, Z0), (x1, yo + 0.03, Z0 + 0.10), woodh, 0.001); box("sj%d_t" % i, (x0, yo, Z1 - 0.035), (x1, yo + 0.03, Z1), woodh, 0.001)
        box("sj%d_p" % i, (x0 + 0.03, yo + 0.024, Z0 + 0.10), (x1 - 0.03, yo + 0.026, Z1 - 0.035), m)
        for k in (1, 2, 3):
            zz = Z0 + 0.10 + (Z1 - 0.135 - Z0) * k / 4
            box("sj%d_h%d" % (i, k), (x0 + 0.03, yo + 0.006, zz - 0.004), (x1 - 0.03, yo + 0.022, zz + 0.004), woodh)
        xx = (x0 + x1) / 2
        box("sj%d_v" % i, (xx - 0.004, yo + 0.006, Z0 + 0.10), (xx + 0.004, yo + 0.022, Z1 - 0.035), wood)
    dark = simple("room_dark", (0.05, 0.045, 0.04), rough=0.9)
    box("room_floor", (-1.0, 3.25, Z0 - 0.03), (1.0, 5.2, Z0 - 0.0005), dark)
    box("room_back", (-1.0, 5.2, 0.0), (1.0, 5.3, 2.45), dark)
    box("room_L", (-1.1, 3.25, 0.0), (-1.0, 5.3, 2.45), dark); box("room_R", (1.0, 3.25, 0.0), (1.1, 5.3, 2.45), dark)
    box("room_ceil", (-1.1, 3.25, 2.40), (1.1, 5.3, 2.50), dark)
    L = point("room_lamp", lamp_pos, lamp, radius=radius, color=color)
    return {"lamp": L, "floor": Z0 + 0.10, "plane": BY}
