"""kage_scenes.py: the choreography of the shadow scenes, shared by the Blender shots and the 2D preview
(tools/kage_anim.py). Each scene returns actors: {name: dict(parts, face, scale, origin=(x, z) world on the stage floor,
keys=[(frame, pose, root, ease)])}. World x is across the screen (0 = centre), z is up from the stage floor."""
import math
import kage as K

def wx2l(wx, ox, face, scale):
    return (wx - ox) / (face * scale)

def lift(N=216, S=0.62, boy_h=1.05, boy_hat=True, father_fn=None, kid_fn=None, tag="lift", style="high"):
    """7:10: he comes in, crouches, arms open; the child runs in and leaps; he catches. Then, by style:
    "high"      he lifts him high (takai-takai), three times, brings him down into a hug and carries him off;
    "swing"     he swings him side to side by the armpits, legs flying, then the hug;
    "strain"    the boy is too big now: he gets him to his chest, wobbles, gives up and sets him down, and pats his head;
    "shoulders" one lift high, then over his head onto his shoulders, and he walks off with her riding there."""
    man = father_fn() if father_fn else K.adult_man(case=False)
    kid = kid_fn() if kid_fn else K.child(boy_h, hat=boy_hat)
    FX, KX = 0.0, 0.0       # origins
    fl = lambda wx: wx2l(wx, FX, -1, S)      # father faces -x (he comes in from the right)
    kl = lambda wx: wx2l(wx, KX, 1, S)
    crouch = {"thighN": 95, "shinN": -120, "footN": 25, "thighF": 70, "shinF": -135, "footF": 65, "uarmN": 62, "farmN": 22, "uarmF": 50, "farmF": 32, "head": 12}
    catch = dict(crouch, uarmN=78, farmN=14, uarmF=70, farmF=18, head=8)
    legs = {"thighN": 11, "shinN": -5, "thighF": -11, "shinF": -2}          # feet apart: two legs, not one stalk
    hold = dict(legs, uarmN=105, farmN=18, uarmF=98, farmF=22, head=14)
    high = dict(legs, uarmN=146, farmN=12, uarmF=140, farmF=16, head=26)
    mid = {"uarmN": 118, "farmN": 30, "uarmF": 112, "farmF": 34, "head": 18, "thighN": 18, "shinN": -28, "thighF": -6, "shinF": -20}   # knees give
    hug = dict(legs, uarmN=35, farmN=105, uarmF=25, farmF=110, head=-6)
    carry = dict(legs, uarmN=18, farmN=125, uarmF=12, farmF=130, head=6)      # hands up at her shins on his shoulders
    X = fl(0.40)
    fk = K.gait(1, 40, fl(1.45), X, "walk", h=1.0)
    fk += [(46, {}, (X, 0.0, 2.0), "out"),                          # stop: the weight settles back
           (54, {"head": -4}, (X, 0.0, -1.0), "inout"),
           (60, dict(crouch, uarmN=20, farmN=10, uarmF=15, farmF=8), (X, -0.30, -14.0), "antic"),
           (70, crouch, (X, -0.40, -20.0), "back"),                # arms open
           (80, catch, (X, -0.40, -18.0), "inout"),                # the catch
           (86, dict(catch, thighN=80, shinN=-100, thighF=60, shinF=-115), (X, -0.33, -16.0), "in")]   # takes the weight
    sw = lambda f: 0.0                                               # the boy's swing angle (style "swing")
    if style == "high":
        fk += [(102, hold, (X, 0.0, 0.0), "out"),
               (114, high, (X, 0.0, 4.0), "back"),                     # takai-takai
               (124, mid, (X, -0.03, 2.0), "inout"),
               (134, high, (X, 0.0, 5.0), "back"),
               (146, mid, (X, -0.03, 2.0), "inout"),
               (158, dict(high, head=28), (X, 0.0, 6.0), "back"),
               (176, hug, (X, 0.0, -2.0), "inout"),
               (184, dict(hug, head=-10), (X, 0.0, -3.0), "inout")]
    elif style == "swing":
        def sw(f):
            if f < 104: return 0.0
            amp = 40.0 * min(1.0, (f - 104) / 10.0) * (1.0 if f < 146 else max(0.0, 1 - (f - 146) / 14.0))
            return amp * math.sin(2 * math.pi * (f - 104) / 28.0)
        fk += [(102, hold, (X, 0.0, 0.0), "out")]
        for f in range(106, 162, 4):
            s_ = math.sin(2 * math.pi * (f - 104) / 28.0)
            fk.append((f, dict(hold, uarmN=104 + 10 * s_, uarmF=97 + 10 * s_, head=16 + 6 * s_, thighN=14, thighF=-14), (X, -0.02, 4.0 * s_), "inout"))
        fk += [(176, hug, (X, 0.0, -2.0), "inout"), (184, dict(hug, head=-10), (X, 0.0, -3.0), "inout")]
    elif style == "strain":
        deep = {"thighN": 34, "shinN": -60, "thighF": 12, "shinF": -44}
        fk += [(100, dict(deep, uarmN=78, farmN=42, uarmF=72, farmF=46, head=-6), (X, -0.11, 7.0), "out"),     # only to his chest
               (108, dict(deep, uarmN=96, farmN=30, uarmF=90, farmF=34, head=4, thighN=24, shinN=-40), (X, -0.07, 10.0), "inout"),   # tries for higher
               (114, dict(deep, uarmN=82, farmN=40, uarmF=76, farmF=44, head=-8), (X, -0.12, 3.0), "inout"),   # wobbles
               (120, dict(deep, uarmN=94, farmN=32, uarmF=88, farmF=36, head=2), (X, -0.08, 11.0), "inout"),
               (130, dict(deep, uarmN=70, farmN=44, uarmF=64, farmF=48, head=-12, thighN=46, shinN=-80), (X, -0.17, -3.0), "inout"),   # gives up
               (142, dict(crouch, uarmN=58, farmN=30, uarmF=50, farmF=34, head=-4), (X, -0.30, -12.0), "inout"),   # sets him down
               (152, dict(legs, uarmN=50, farmN=14, uarmF=6, farmF=10, head=-20), (X, -0.03, -10.0), "inout"),   # hand on his head
               (158, dict(legs, uarmN=55, farmN=8, uarmF=6, farmF=10, head=-18), (X, -0.02, -9.0), "inout"),
               (164, dict(legs, uarmN=50, farmN=14, uarmF=6, farmF=10, head=-20), (X, -0.03, -10.0), "inout"),
               (176, dict(legs, uarmN=8, farmN=10, uarmF=6, farmF=10, head=-4), (X, 0.0, -1.0), "inout")]
    elif style == "shoulders":
        fk += [(102, hold, (X, 0.0, 0.0), "out"),
               (114, high, (X, 0.0, 4.0), "back"),
               (126, dict(high, uarmN=164, farmN=26, uarmF=158, farmF=30, head=24), (X, 0.0, 3.0), "inout"),   # up and over
               (140, carry, (X, -0.03, -1.0), "inout"),                 # onto his shoulders
               (150, dict(carry, thighN=20, shinN=-30, thighF=-4, shinF=-20), (X, -0.05, -2.0), "inout"),   # a bounce
               (160, carry, (X, 0.0, -1.0), "back"),
               (172, dict(carry, thighN=20, shinN=-30, thighF=-4, shinF=-20), (X, -0.05, -2.0), "inout"),
               (184, carry, (X, 0.0, -1.0), "back")]
    arms = carry if style == "shoulders" else (hug if style != "strain" else dict(uarmN=8, farmN=10, uarmF=6, farmF=10))
    fk += [(f, dict(p, uarmN=arms["uarmN"], farmN=arms["farmN"], uarmF=arms["uarmF"], farmF=arms["farmF"], head=-8 if style != "shoulders" else 6), r, e)
           for f, p, r, e in K.gait(186, N, X, fl(-1.30), "walk", h=1.0)]
    # the child: runs in, leaps; from the catch on, the armpits ride the father's hands
    KXs = kl(-0.06)
    kk = [(1, {}, (kl(-1.6), 0.0, 0.0), "lin")] + K.gait(20, 66, kl(-1.45), KXs - 0.10 / S, "run", h=0.6)
    leap = {"uarmN": 150, "farmN": 10, "uarmF": 132, "farmF": 20, "thighN": 55, "shinN": -70, "thighF": -30, "shinF": -60, "head": 6}
    kk += [(72, dict(leap, thighN=10, shinN=-30, thighF=-10, shinF=-20), (KXs - 0.06 / S, -0.03, -14.0), "antic"),
           (80, leap, (KXs, 0.10, -8.0), "out")]
    held_pose = lambda f: {"uarmN": 158, "farmN": 8, "uarmF": 118 + 28 * math.sin(f * 0.37), "farmF": 20 + 18 * math.sin(f * 0.37 + 0.8),   # the free arm waves
                           "thighN": 22 + 34 * math.sin(f * 0.55), "shinN": -40 - 35 * max(0.0, math.sin(f * 0.55 + 1.2)),
                           "thighF": 8 - 32 * math.sin(f * 0.55), "shinF": -34 - 35 * max(0.0, -math.sin(f * 0.55 + 1.2)),
                           "head": 16 + 8 * math.sin(f * 0.29)}
    swing_pose = lambda f: {"uarmN": 162, "farmN": 6, "uarmF": 156, "farmF": 10, "head": 22,
                            "thighN": 14 - 0.45 * sw(f + 5), "shinN": -12, "thighF": 4 - 0.45 * sw(f + 5), "shinF": -8}   # legs fly, lagging the swing
    hug_pose = {"uarmN": 120, "farmN": 70, "uarmF": 110, "farmF": 80, "thighN": 70, "shinN": -95, "thighF": 60, "shinF": -100, "head": -10}
    stand_pose = lambda f: {"head": 22 + 6 * math.sin(f * 0.5), "uarmN": 30, "farmN": 60, "uarmF": 20, "farmF": 64}   # laughing up at him
    blend = lambda p, q, u: {k: p.get(k, 0.0) * (1 - u) + q.get(k, 0.0) * u for k in set(p) | set(q)}
    lerp3 = lambda a, b, u: tuple(x + (y - x) * u for x, y in zip(a, b))
    hb = boy_h / 1.05
    A = {}
    kid2 = None
    if style == "shoulders":
        kid2 = kid_fn() if kid_fn else K.child(boy_h, hat=boy_hat)
        k2 = []
        hip = [p for p in kid2 if p[0] == "thighN"][0][2]
        neck = [p for p in man if p[0] == "head"][0][2]
        ride = lambda f: {"thighN": 84, "shinN": -88, "thighF": 78, "shinF": -84, "uarmN": 36, "farmN": 70,
                          "uarmF": 172 + 14 * math.sin(f * 0.33), "farmF": 14, "head": 10 + 6 * math.sin(f * 0.27)}
    for f in range(82, N + 1, 2):
        fp, fr = K.sample(fk, f)
        hand = K.part_point(man, fp, fr, "handN", (0.0, 0.80))                 # father local plane
        wxz = (FX + hand[0] * -S, hand[1] * S)                                    # world
        tgt = (wx2l(wxz[0], KX, 1, S), wxz[1] / S)
        if style in ("high", "swing", "shoulders"):
            u = min(1.0, max(0.0, (f - 160) / 16.0)) if style != "shoulders" else 0.0
            base = held_pose(f) if style != "swing" or f < 104 or f > 160 else swing_pose(f)
            p = base if u <= 0 else blend(base, hug_pose, u)
            deg = (0.0 if f < 100 else 4.0 * (1 - u)) + sw(f)
            rr = K.root_for(kid, p, deg, "torso", (0.03 if u < 1 else 0.10, 0.74 * hb), tgt)
        else:   # strain: rides the hands to 132, then is set down and stands, laughing
            p0 = held_pose(f); r0 = K.root_for(kid, p0, 0.0 if f < 100 else 3.0, "torso", (0.03, 0.74 * hb), tgt)
            stand = (KXs + 0.10 / S, 0.0, 0.0)
            u = K.ease(min(1.0, max(0.0, (f - 132) / 14.0)), "inout")
            p = blend(p0, stand_pose(f), u); rr = lerp3(r0, stand, u)
            if f >= 152: rr = (stand[0], 0.012 * abs(math.sin(f * 0.5)), 0.0)
        kk.append((f, p, rr, "lin"))
        if kid2 is not None:     # her mirror twin, who takes over at the top of the lift and rides his shoulders
            t2 = (wx2l(wxz[0], 0.0, -1, S), wxz[1] / S)
            ra = K.root_for(kid2, held_pose(f), 0.0, "torso", (0.03, 0.74 * hb), t2)
            nk = K.part_point(man, fp, fr, "head", neck)
            tb = (wx2l(FX + nk[0] * -S, 0.0, -1, S), nk[1])
            rb = K.root_for(kid2, ride(f), 0.0, "thighN", hip, tb)
            v = K.ease(min(1.0, max(0.0, (f - 126) / 14.0)), "inout")
            k2.append((f, blend(held_pose(f), ride(f), v), lerp3(ra, rb, v), "lin"))
    A["father"] = dict(parts=man, face=-1, scale=S, origin=(FX, 0.0), keys=fk, shut=[(172, 192)])
    A["boy"] = dict(parts=kid, face=1, scale=S, origin=(KX, 0.0), keys=kk, shut=[(168, 194)])
    if kid2 is not None:
        A["boy"]["fade"] = [(1, 1.0), (125, 1.0), (126, 0.0)]
        A["boy2"] = dict(parts=kid2, face=-1, scale=S, origin=(0.0, 0.0), keys=[(1, k2[0][1], k2[0][2], "lin")] + k2,
                         fade=[(1, 0.0), (125, 0.0), (126, 1.0)])
    return A

def door(N=144, door0=70, S=1.0, wx0=1.5, wx1=0.42, who="father"):
    """7:10 at the front door, seen through its frosted glass: he walks up in profile (the porch lamp behind him), stops,
    settles, shifts the case to the far hand and reaches for the door; it slides at door0."""
    man = K.son() if who == "son" else K.adult_man(case=True, case_hand="F")
    fl = lambda wx: wx2l(wx, 0.0, -1, S)
    X = fl(wx1)
    k = K.gait(1, door0 - 24, fl(wx0), X, "walk")
    k += [(door0 - 18, {}, (X, 0.0, 2.5), "out"),
          (door0 - 10, {"head": -6, "uarmN": 8}, (X, 0.0, -0.5), "inout"),
          (door0 - 2, {"head": -2, "uarmN": 58, "farmN": 38}, (X + 0.02, 0.0, -2.0), "inout"),
          (door0 + 4, {"head": 0, "uarmN": 62, "farmN": 30}, (X + 0.02, 0.0, -3.0), "inout"),
          (door0 + 24, {"head": 4, "uarmN": 40, "farmN": 20, "thighN": 18, "shinN": -12}, (X + 0.30, 0.0, -4.0), "inout"),
          (N, {"head": 4, "uarmN": 20, "farmN": 10, "thighN": 10}, (X + 0.55, 0.0, -2.0), "inout")]
    return {"father": dict(parts=man, face=-1, scale=S, origin=(0.0, 0.0), keys=k)}


# ---------------------------------------------------------------- vocabulary
def seiza(adult=True):
    return {"thighN": 88, "shinN": -172, "footN": 75, "thighF": 92, "shinF": -176, "footF": 75}

SEIZA_Z = {"man": -0.68, "child": -0.345, "woman": -0.66}

def prop(kind, parent=None, at=(0.0, 0.0), layer=0):
    o, pv = K.thing(kind)
    o = [(x + at[0], z + at[1]) for x, z in o]
    return (kind, parent, (pv[0] + at[0], pv[1] + at[1]), o, 0, layer)

def wait(N=216, S=0.62, h=1.08):
    """7:10, the door shut: on the paper the boy sits waiting for him, facing the hall; the evening goes; his head drops
    and he lies down where he waited, asleep."""
    kid = K.child(h, hat=False)
    X = wx2l(-0.15, 0.0, -1, S)
    sz = SEIZA_Z["child"] * h / 1.05
    st = seiza()
    k = [(1, dict(st, uarmN=8, farmN=40, uarmF=4, farmF=44, head=4), (X, sz, 0.0), "lin"),
         (40, dict(st, uarmN=8, farmN=40, uarmF=4, farmF=44, head=6), (X, sz, 1.0), "inout"),
         (54, dict(st, uarmN=8, farmN=40, uarmF=4, farmF=44, head=-2), (X, sz, -2.0), "inout"),        # leans to listen
         (70, dict(st, uarmN=8, farmN=40, uarmF=4, farmF=44, head=-4), (X, sz, -4.0), "inout"),
         (110, dict(st, uarmN=0, farmN=20, uarmF=-4, farmF=24, head=-22), (X, sz, -6.0), "inout"),    # the head drops
         (130, dict(st, uarmN=0, farmN=20, uarmF=-4, farmF=24, head=-30), (X, sz - 0.01, -12.0), "inout"),
         (140, dict(st, uarmN=0, farmN=20, uarmF=-4, farmF=24, head=-14), (X, sz, -4.0), "back"),     # jerks awake
         (176, dict(st, uarmN=0, farmN=20, uarmF=-4, farmF=24, head=-34), (X, sz - 0.02, -16.0), "inout"),
         (200, dict(st, uarmN=-6, farmN=8, uarmF=-8, farmF=10, head=-40), (X, sz - 0.03, -30.0), "inout"),          # asleep where he waited
         (N, dict(st, uarmN=-6, farmN=8, uarmF=-8, farmF=10, head=-42), (X, sz - 0.03, -31.0), "inout")]
    return {"boy": dict(parts=kid, face=-1, scale=S, origin=(0.0, 0.0), keys=k, shut=[(118, 138), (186, N + 2)])}

def funeral(N=168, S=0.62):
    """the night of the funeral: the mother and the boy kneel before the family altar; he sobs, his shoulders shake;
    she shuffles to him on her knees, wraps her arms round him and bows her head onto his; he leans back into her."""
    mum = K.woman(); kid = K.child(1.10, hat=False)
    alt = [prop("butsudan")]
    KX = wx2l(-0.22, 0.0, -1, S)
    m0, m1 = wx2l(0.24, 0.0, -1, S), wx2l(0.02, 0.0, -1, S)
    zm = SEIZA_Z["woman"]; zk = SEIZA_Z["child"] * 1.10 / 1.05
    st = seiza()
    mk = [(1, dict(st, uarmN=10, farmN=60, uarmF=6, farmF=64, head=-18), (m0, zm, -8.0), "lin"),
          (60, dict(st, uarmN=10, farmN=60, uarmF=6, farmF=64, head=-20), (m0, zm, -9.0), "inout"),
          (72, dict(st, uarmN=10, farmN=60, uarmF=6, farmF=64, head=-6), (m0, zm, -3.0), "inout"),        # she hears him
          (88, dict(st, uarmN=40, farmN=30, uarmF=20, farmF=40, head=-10), (m0 + (m1 - m0) * 0.45, zm + 0.02, -14.0), "antic"),   # goes to him on her knees
          (104, dict(st, uarmN=64, farmN=58, uarmF=50, farmF=70, head=-22), (m1, zm, -22.0), "inout"),   # arms round him
          (124, dict(st, uarmN=58, farmN=72, uarmF=46, farmF=80, head=-34), (m1, zm, -18.0), "inout"),   # head bowed onto his
          (N, dict(st, uarmN=58, farmN=74, uarmF=46, farmF=82, head=-36), (m1, zm, -17.0), "inout")]
    kk = []
    for f in range(1, N + 1, 2):
        sob = (0.0 if f < 20 else 1.0) * (1.0 if f < 110 else max(0.0, 1 - (f - 110) / 40.0))
        jit = sob * (3.5 * math.sin(f * 1.7) + 2.0 * math.sin(f * 2.9 + 1.0))
        lean = -30.0 if f < 104 else -30.0 + 46.0 * K.ease((f - 104) / 28.0, "inout")     # he leans back into her
        kk.append((f, dict(st, uarmN=30, farmN=124, uarmF=26, farmF=128, head=-26 + jit * 0.6 + (10.0 if f > 120 else 0.0)), (KX, zk + 0.004 * jit, lean + jit), "lin"))
    return {"altar": dict(parts=alt, face=-1, scale=S, origin=(-0.62, 0.0), keys=[(1, {}, (0, 0, 0), "lin")]),
            "mother": dict(parts=mum, face=-1, scale=S, origin=(0.0, 0.0), keys=mk),
            "boy": dict(parts=kid, face=-1, scale=S, origin=(0.0, 0.0), keys=kk)}


def altar_visit(who, N=72, S=0.62, X=0.22):
    """one 7:10 of the years: he kneels before the altar, puts his hands together, bows, and stays a moment."""
    fn, sz = {"boy": (lambda: K.child(1.12, hat=False), SEIZA_Z["child"] * 1.12 / 1.05),
              "school": (lambda: K.child(1.32, hat=False, bag=True), SEIZA_Z["child"] * 1.32 / 1.05),
              "teen": (lambda: K.teen(1.66), SEIZA_Z["man"] * 1.66 / 1.75),
              "man": (lambda: K.adult_man(case=False), SEIZA_Z["man"])}[who]
    parts = fn(); x = wx2l(X, 0.0, -1, S); st = seiza()
    g = dict(st, uarmN=34, farmN=112, uarmF=30, farmF=116)
    k = [(1, dict(g, head=-4), (x, sz, -2.0), "lin"),
         (18, dict(g, head=-14), (x, sz, -24.0), "inout"),
         (40, dict(g, head=-16), (x, sz, -26.0), "inout"),
         (58, dict(g, head=-4), (x, sz, -3.0), "inout"),
         (N, dict(g, head=-2), (x, sz, -2.0), "inout")]
    return {who: dict(parts=parts, face=-1, scale=S, origin=(0.0, 0.0), keys=k)}

def growth(N=288, S=0.62):
    """the years at the altar: four 7:10s, one boy growing into a man; each visit fades into the next."""
    seg = N // 4
    A = {"altar": dict(parts=[prop("butsudan")], face=-1, scale=S, origin=(-0.62, 0.0), keys=[(1, {}, (0, 0, 0), "lin")])}
    for i, who in enumerate(("boy", "school", "teen", "man")):
        v = altar_visit(who, seg + 24, S)
        ac = v[who]; f0 = i * seg
        ac["keys"] = [(f + f0, p, r, e) for f, p, r, e in ac["keys"]]
        ac["shut"] = [(f0 + 14, f0 + 54)]          # eyes shut through the bow
        ac["fade"] = [(max(1, f0 - 6), 0.0 if i else 1.0), (f0 + 6, 1.0), (f0 + seg - 6, 1.0), (f0 + seg + 6, 0.0 if i < 3 else 1.0)]
        A[who] = ac
    return A

def morning(N=144, S=0.62):
    """the first morning: at the low table he holds the new daruma and paints its first eye; the boy kneels beside him
    and leans in to watch."""
    man = K.adult_man(case=False) + [prop("brush", "handN", (0.0, 0.80), 1)]
    kid = K.child(1.05, hat=False)
    tab = [prop("table"), prop("daruma", None, (-0.02, 0.30), 0)]
    MX = wx2l(-0.32, 0.0, 1, S); KX = wx2l(-0.62, 0.0, 1, S)
    st = seiza()
    hold = dict(st, uarmF=40, farmF=60, head=-16)
    mk = [(1, dict(hold, uarmN=30, farmN=60), (MX, SEIZA_Z["man"], -6.0), "lin"),
          (30, dict(hold, uarmN=50, farmN=80), (MX, SEIZA_Z["man"], -8.0), "inout"),
          (48, dict(hold, uarmN=62, farmN=62), (MX, SEIZA_Z["man"], -14.0), "antic"),       # the brush comes to the eye
          (60, dict(hold, uarmN=64, farmN=58), (MX, SEIZA_Z["man"], -15.0), "inout"),
          (78, dict(hold, uarmN=60, farmN=64), (MX, SEIZA_Z["man"], -15.0), "inout"),       # paints
          (96, dict(hold, uarmN=40, farmN=90, head=-8), (MX, SEIZA_Z["man"], -6.0), "out"),
          (120, dict(hold, uarmN=30, farmN=70, head=10), (MX, SEIZA_Z["man"], -2.0), "inout"),   # turns his head to the boy
          (N, dict(hold, uarmN=30, farmN=70, head=12), (MX, SEIZA_Z["man"], -2.0), "inout")]
    kz = SEIZA_Z["child"]
    kk = [(1, dict(st, uarmN=10, farmN=50, head=0), (KX, kz, 0.0), "lin"),
          (40, dict(st, uarmN=10, farmN=50, head=-6), (KX, kz, -14.0), "inout"),
          (60, dict(st, uarmN=30, farmN=40, head=-10), (KX, kz, -24.0), "antic"),          # leans in
          (100, dict(st, uarmN=30, farmN=40, head=-8), (KX, kz, -22.0), "inout"),
          (124, dict(st, uarmN=150, farmN=20, uarmF=140, farmF=30, head=14), (KX, kz + 0.05, 2.0), "back"),   # arms up: yay
          (N, dict(st, uarmN=145, farmN=24, uarmF=135, farmF=34, head=12), (KX, kz + 0.04, 0.0), "inout")]
    return {"table": dict(parts=tab, face=1, scale=S, origin=(0.0, 0.0), keys=[(1, {}, (0, 0, 0), "lin")]),
            "father": dict(parts=man, face=1, scale=S, origin=(0.0, 0.0), keys=mk),
            "boy": dict(parts=kid, face=1, scale=S, origin=(0.0, 0.0), keys=kk)}
