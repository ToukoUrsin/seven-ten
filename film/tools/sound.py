#!/usr/bin/env python3
"""sound.py: the whole soundtrack of "7:10" from code: a room-tone bed, synthesised effects placed on their frames, the
score from music.py, mastered to about -16 LUFS. numpy/scipy only.

  python3 sound.py cut.json OUT.wav [--title 5 --credits 12]
Needs music.py and audiolib.py beside it (copied in by the caller). Writes OUT.wav, OUT.json (placements, loudness).
"""
import sys, json, math, subprocess, os
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from audiolib import SR, db, rng, filt, fade, reverb_ir, convolve, pan, place, stereo, write_wav, read_wav, master, lufs, true_peak_db

IR = {}
def room(x, wet=0.22, sec=1.2, seed="genkan", damp=0.7):
    k = (sec, seed)
    if k not in IR: IR[k] = reverb_ir(sec, seed, damp=damp, predelay=0.008)
    y = stereo(x); y = np.concatenate([y, np.zeros((int(sec * SR), 2))])
    return y + convolve(y, IR[k]) * wet

def span(x, p):
    """pan a mono or stereo sound, constant power, p in -1..1."""
    a = (p + 1) * np.pi / 4; g = np.array([np.cos(a), np.sin(a)]) * np.sqrt(2)
    return stereo(x) * g

def env_exp(n, tau): return np.exp(-np.arange(n) / SR / tau)
def T(sec): return int(sec * SR)
def noise(n, seed): return rng(seed).standard_normal(n)

# ---------------------------------------------------------------- the sounds
def tok(seed=0, vel=1.0, pitch=1.0):
    """the daruma's knock: a hollow papier-mache shell on wood. A few damped modes and a dry click."""
    r = rng("tok%s" % seed); n = T(0.35); t = np.arange(n) / SR
    y = np.zeros(n)
    for f, a, tau in ((310, 1.0, 0.050), (720, 0.6, 0.032), (1480, 0.35, 0.020), (2650, 0.18, 0.012)):
        f = f * pitch * (1 + 0.03 * r.standard_normal())
        y += a * np.sin(2 * np.pi * f * t + r.random() * 6.28) * np.exp(-t / tau)
    c = filt(noise(T(0.01), "tc%s" % seed), 1500, 7000) * env_exp(T(0.01), 0.002) * 0.5
    y[:len(c)] += c
    y[:T(0.002)] *= np.linspace(0, 1, T(0.002))
    return room(y * 0.5 * vel, wet=0.18)

def rocking(seed=0, n_toks=6, first=0.42, vel=1.0):
    """a rocking doll: knocks with shortening gaps and falling level as it settles."""
    out = np.zeros((T(4.0), 2)); t = 0.0; g = first
    for k in range(n_toks):
        place(out, tok(seed * 10 + k, vel * (0.75 ** k), 1.0 + 0.04 * k), t)
        t += g; g *= 0.72
    return out

def tick(seed=0, vel=1.0):
    n = T(0.03); y = filt(noise(n, "tk%s" % seed), 2500, 9000) * env_exp(n, 0.003)
    y[:T(0.001)] *= np.linspace(0, 1, T(0.001))
    return room(y * 0.25 * vel, wet=0.10, sec=0.6)

def chime(notes=(659.3, 523.3), gap=1.1, vel=1.0):
    """a wall clock's struck rods: inharmonic partials, long ring."""
    out = np.zeros((T(len(notes) * gap + 4.5), 2))
    for i, f0 in enumerate(notes):
        n = T(4.0); t = np.arange(n) / SR; y = np.zeros(n)
        for ratio, a, tau in ((1.0, 1.0, 2.2), (2.76, 0.45, 0.9), (5.40, 0.22, 0.45), (8.93, 0.10, 0.2)):
            y += a * np.sin(2 * np.pi * f0 * ratio * t) * np.exp(-t / tau)
        y[:T(0.003)] *= np.linspace(0, 1, T(0.003))
        place(out, room(y * 0.22 * vel, wet=0.35, sec=2.0), i * gap)
    return out

def door_slide(dur=1.6, seed=0, vel=1.0, end_thunk=True):
    """the aluminium front door on its rollers: a gritty low rumble, glass buzz, a soft stop."""
    n = T(dur); e = np.sin(np.linspace(0, np.pi, n)) ** 0.6
    grit = filt(noise(n, "ds%s" % seed), 120, 900) * (0.6 + 0.4 * filt(noise(n, "dg%s" % seed), None, 12) * 4)
    buzz = filt(noise(n, "db%s" % seed), 1800, 4200) * 0.15
    y = (grit + buzz) * e * 0.18 * vel
    out = room(y, wet=0.2)
    if end_thunk: place(out, thump(0.6 * vel, seed + 5, lo=70, hi=500), dur - 0.05)
    return out

def thump(vel=1.0, seed=0, lo=50, hi=400, tau=0.07):
    n = T(0.5); t = np.arange(n) / SR
    y = np.sin(2 * np.pi * (70 + 60 * np.exp(-t / 0.02)) * t) * np.exp(-t / tau)
    y += filt(noise(n, "th%s" % seed), lo, hi) * np.exp(-t / (tau * 0.5)) * 0.6
    return room(y * 0.5 * vel, wet=0.25)

def slam(vel=1.0, seed=0):
    out = np.zeros((T(2.5), 2)); place(out, thump(vel * 1.2, seed, tau=0.09), 0)
    n = T(0.6); rat = filt(noise(n, "sl%s" % seed), 2000, 7000) * env_exp(n, 0.09) * (np.sin(np.arange(n) / SR * 2 * np.pi * 38) > 0)
    place(out, room(rat * 0.12 * vel, wet=0.3), 0.01)
    return out

def bed(kind, dur, seed=0, vel=1.0):
    n = T(dur)
    if kind == "room":
        y = filt(np.cumsum(noise(n, "rm%s" % seed)) * 0.02, 30, 400) + filt(noise(n, "rh%s" % seed), 200, 2000) * 0.08
        return stereo(fade(y * 0.03 * vel, 1.0, 1.0)) * np.array([1.0, 0.97])
    if kind == "rain":
        y = filt(noise(n, "ra%s" % seed), 400, 6000) * 0.05
        r = rng("rd%s" % seed)
        for t in r.uniform(0, dur, int(dur * 70)):
            k = T(t); m = min(T(0.012), n - k)
            if m > 0: y[k:k + m] += filt(r.standard_normal(m), 1500, 9000) * env_exp(m, 0.002) * r.uniform(0.05, 0.25)
        return room(fade(y * 0.5 * vel, 0.8, 0.8), wet=0.25)[:n]
    if kind == "cicadas":
        t = np.arange(n) / SR; car = filt(noise(n, "ci%s" % seed), 3800, 6500)
        am = (0.5 + 0.5 * np.sin(2 * np.pi * 46 * t)) * (0.6 + 0.4 * np.sin(2 * np.pi * 0.35 * t))
        return stereo(fade(car * am * 0.05 * vel, 1.0, 1.0))
    if kind == "wind":
        t = np.arange(n) / SR; y = filt(noise(n, "wi%s" % seed), 80, 900) * (0.5 + 0.5 * np.sin(2 * np.pi * 0.21 * t + 1) ** 2)
        return stereo(fade(y * 0.07 * vel, 1.0, 1.0))
    if kind == "birds":
        y = np.zeros(n); r = rng("bi%s" % seed)
        for t0 in np.sort(r.uniform(0, dur - 0.3, int(dur * 1.6))):
            for c in range(r.integers(2, 5)):
                m = T(0.06); tt = np.arange(m) / SR; f0 = r.uniform(3200, 5200)
                ch = np.sin(2 * np.pi * (f0 * tt + r.uniform(-9000, 9000) * tt * tt)) * np.sin(np.pi * tt / tt[-1]) ** 2
                k = T(t0 + c * 0.09)
                if k + m < n: y[k:k + m] += ch * r.uniform(0.02, 0.05)
        return room(y * vel, wet=0.35, sec=1.5)[:n]
    if kind == "rumble":
        t = np.arange(n) / SR; e = np.clip(t / (dur * 0.5), 0, 1) ** 1.5
        y = filt(noise(n, "ru%s" % seed), 18, 90) * 1.6 + filt(noise(n, "rr%s" % seed), 150, 900) * 0.25 * (np.abs(filt(noise(n, "rm2"), None, 8)) * 6)
        return stereo(y * e * 0.35 * vel)
    raise ValueError(kind)

def crash(seed=0, dur=4.0, vel=1.0):
    """everything falls: a run of thumps, rattles and debris, thinning out."""
    out = np.zeros((T(dur + 2), 2)); r = rng("cr%s" % seed)
    for t0 in np.sort(r.uniform(0, dur, 26)):
        w = math.exp(-t0 / (dur * 0.5))
        if r.random() < 0.5: place(out, thump(vel * w * r.uniform(0.5, 1.2), int(t0 * 100), tau=r.uniform(0.04, 0.12)), t0)
        else:
            m = T(r.uniform(0.05, 0.3)); y = filt(r.standard_normal(m), 800, 6000) * env_exp(m, 0.04) * 0.25 * w * vel
            place(out, span(room(y, wet=0.3), r.uniform(-0.6, 0.6)), t0)
    return out

def steps(n_steps=6, gap=0.17, vel=1.0, seed=0):
    out = np.zeros((T(n_steps * gap + 1), 2))
    for k in range(n_steps):
        m = T(0.06); y = filt(noise(m, "st%s%d" % (seed, k)), 200, 2500) * env_exp(m, 0.012) * 0.25 * vel
        place(out, span(room(y, wet=0.15), 0.25 * (-1) ** k), k * gap)
    return out

def brush(dur=1.2, vel=1.0, seed=0):
    n = T(dur); e = np.sin(np.linspace(0, np.pi, n)) ** 2
    y = filt(noise(n, "br%s" % seed), 700, 5000) * e * 0.04 * vel
    return room(y, wet=0.12, sec=0.6)

def crayon(strokes=6, vel=1.0, seed=0):
    out = np.zeros((T(strokes * 0.7 + 1), 2)); r = rng("cy%s" % seed); t = 0.0
    for k in range(strokes):
        d = r.uniform(0.3, 0.6); m = T(d)
        g = (np.abs(filt(r.standard_normal(m), None, 60)) * 8) ** 1.5
        y = filt(r.standard_normal(m), 900, 4500) * g * np.sin(np.linspace(0, np.pi, m)) * 0.05 * vel
        place(out, room(y, wet=0.08, sec=0.5), t); t += d + r.uniform(0.08, 0.25)
    return out

def roll(dur=1.5, vel=1.0, seed=0):
    n = T(dur); t = np.arange(n) / SR
    y = filt(noise(n, "ro%s" % seed), 120, 1200) * (0.6 + 0.4 * np.sin(2 * np.pi * 9 * t)) * np.exp(-t / (dur * 0.5)) * 0.08 * vel
    return room(y, wet=0.2)

def click(vel=1.0):
    n = T(0.02); y = filt(noise(n, "ck"), 1500, 6000) * env_exp(n, 0.003) * 0.25 * vel
    return room(y, wet=0.15)

# ---------------------------------------------------------------- the score
def score(length, path, S=None):
    """sections' "at" is (shot id, seconds into that shot as written in film.py); S resolves it (see main)."""
    here = os.path.dirname(os.path.abspath(__file__))
    cue = {"bpm": 66, "length_s": length, "key": "F major", "seed": 7, "progression": ["I", "vi", "IV", "Isus"], "chord_bars": 2,
           "sections": [{"at": ("01", 0.0), "kind": "drone", "level": -15},   # a quiet bed under the painting from the first frame
                        {"at": ("04", 0.0), "kind": "drone", "level": -10},
                        {"at": ("08", 0.0), "kind": "drone", "level": -4},     # shot 8: the music enters with the toe to toe
                        {"at": ("10a", 0.0), "kind": "pulse", "level": -6},    # the ritual montage
                        {"at": ("12n", 0.0), "kind": "drone", "level": -11},   # the night of the funeral
                        {"at": ("15a", 0.0), "kind": "pulse", "level": -6},    # the years
                        {"at": ("15h", 0.0), "kind": "drone", "level": -10},   # the years thin out
                        {"at": ("17", 0.0), "kind": "out"},                    # the quake: no music
                        {"at": ("19", 5.5), "kind": "build", "level": -6},
                        {"at": ("20", 3.0), "kind": "drop", "level": -3},      # it stands up
                        {"at": ("22", 0.0), "kind": "drone", "level": -6},     # morning after
                        {"at": ("23a", 0.0), "kind": "pulse", "level": -7},    # time
                        {"at": ("27", 0.0), "kind": "drone", "level": -5},     # the base: the drawing
                        {"at": ("29a", 0.0), "kind": "pulse", "level": -4},    # two eyes
                        {"at": ("T", 0.0), "kind": "drone", "level": -6},
                        {"at": ("C", 5.5), "kind": "out"}],
           "hits": []}
    cue["sections"] = [dict(s, at=round(S[s["at"][0]] + s["at"][1], 3)) for s in cue["sections"] if s["at"][0] in S]
    cue["sections"].sort(key=lambda s: s["at"])
    cp = path + ".cue.json"; json.dump(cue, open(cp, "w"))
    subprocess.run([sys.executable, os.path.join(here, "music.py"), cp, path], check=True)
    return stereo(read_wav(path))

# ---------------------------------------------------------------- placements (seconds from the film's start)
OFF, LEN = {}, {}
def events(S):
    """S: shot id -> start time (s)."""
    E = []
    def at(sid, dt, snd, gain=0.0, p=0.0):
        if sid not in S: return                          # a shot cut from the film takes its sounds with it
        if sid in LEN:
            o = OFF.get(sid, 0.0)
            if dt - o >= LEN[sid]: return                # trimmed off the shot's tail
            if dt < o:                                   # trimmed off its head: a bed that runs on starts with the shot
                if dt + len(snd) / SR > o + 0.5: snd = snd[int((o - dt) * SR):]; dt = o
                else: return
        E.append((S[sid] + dt, snd, gain, p, sid))
    at("01", 1.6, brush(1.4), -2)
    at("03", 1.0, crayon(7), -2)
    at("04", 1.2, rocking(4, 5, 0.40), -1)
    for k in range(5): at("06", 0.05 + k, tick(k), -6)
    at("06", 3.0, chime(), -3)
    at("07", 1.5, door_slide(1.8, 1), -2); at("07", 3.6, rocking(7, 4, 0.36, 0.7), -3)
    at("08", 0.35, steps(8, 0.15, 0.9), -3)
    at("09", 0.67, slam(1.0, 9), 0); at("09", 0.72, rocking(9, 6, 0.30, 1.0), -1)
    at("10a", 0.0, bed("rain", 4.2, 1), -4); at("10a", 1.8, tok(101, 0.8), -4)
    at("10b", 0.0, bed("cicadas", 4.2, 2), -6); at("10b", 1.8, tok(102, 0.8), -4)
    at("10c", 0.0, bed("wind", 4.2, 3), -6); at("10c", 1.8, tok(103, 0.8), -4)
    at("11", 0.0, bed("rain", 6.2, 4), -8); at("11", 0.3, chime(), -4)
    for k in range(5): at("12", 0.3 + k, tick(20 + k), -8)
    at("12n", 0.0, bed("wind", 4.2, 121), -16); at("12m", 1.0, bed("wind", 6.2, 12), -16)
    at("12p", 0.0, bed("wind", 6.4, 122), -19)
    for k in range(5): at("24c", 0.05 + k, tick(240 + k), -6)
    at("24c", 3.0, chime(), -3)
    at("13", 0.5, steps(9, 0.22, 0.6, 13), -5)
    for k in range(6): at("14", 0.2 + k, tick(40 + k), -12)
    at("15a", 1.0, thump(0.9, 151), -2); at("15a", 2.0, rocking(151, 6, 0.28, 1.0), -1); at("15a", 2.2, roll(1.2, 0.8, 151), -4)
    at("15b", 0.0, bed("cicadas", 5.6, 5), -10)
    at("15c", 1.375, thump(1.0, 153, 60, 600), -1); at("15c", 1.4, rocking(153, 6, 0.33), -2); at("15c", 0.0, roll(1.4, 0.7, 153), -6)
    for k in range(3): at("15d", 0.1 + k, tick(60 + k), -8)
    at("15d", 2.0, chime((659.3,), vel=0.8), -5)
    at("15e", 0.0, bed("rain", 5.6, 6), -10); at("15e", 1.25, slam(0.7, 155), -3); at("15e", 1.3, rocking(155, 7, 0.36), -1)
    at("15f", 0.0, bed("birds", 5.6, 7), -10)
    at("15g", 0.0, bed("wind", 5.6, 8), -6); at("15g", 0.83, slam(1.0, 157), 0); at("15g", 0.9, rocking(157, 7, 0.4), -1)
    at("15h", 0.0, bed("cicadas", 5.6, 9), -12)
    at("16", 1.08, thump(0.8, 161), -2); at("16", 2.5, rocking(161, 3, 0.22), -3); at("16", 2.5, roll(2.0, 0.8, 161), -4)
    at("16", 4.5, rocking(162, 6, 0.30), -2)
    at("17", 1.5, bed("rumble", 8.5, 17), 0); at("17", 8.4, click(0.8), -6)
    at("18", 0.0, bed("rumble", 4.6, 18, 1.3), 0); at("18", 1.2, crash(18, 4.0), 0); at("18", 2.2, rocking(181, 4, 0.2, 1.1), -2)
    at("20", 1.1, bed("rumble", 2.0, 20, 0.8), -2); at("20", 1.2, rocking(201, 9, 0.45, 1.0), -1)
    at("22", 0.0, bed("birds", 8.0, 22), -8)
    at("23a", 0.0, bed("birds", 15.0, 23), -14)
    at("24", 1.5, door_slide(1.8, 24), -2)
    at("25", 0.35, steps(8, 0.15, 0.9, 25), -3)
    at("26", 0.6, thump(0.5, 26, 100, 900), -4); at("26", 1.2, rocking(260, 3, 0.2, 0.9), -2); at("26", 1.5, roll(2.2, 0.9, 26), -3)
    at("27", 0.2, roll(2.0, 0.7, 27), -4); at("27", 2.2, tok(270, 0.6), -4)
    at("28", 2.5, brush(1.6, 1.0, 28), -1)
    at("30", 0.0, bed("birds", 15.0, 30), -10)
    at("T", 0.4, chime((523.3,), vel=0.9), -4)
    return E

def main():
    cut = json.load(open(sys.argv[1])); out = sys.argv[2]
    title_s = 5.0; credits_s = 12.0
    # S: where each shot's own frame 1 would sit on the film's clock (a shot trimmed with "src" starts src-1 frames late)
    S = {c["id"]: (c["start"] - 1 - (c.get("src", 1) - 1)) / 24.0 for c in cut}
    OFF.update({c["id"]: (c.get("src", 1) - 1) / 24.0 for c in cut}); LEN.update({c["id"]: c["n"] / 24.0 for c in cut})
    end = max((c["start"] - 1 + c["n"]) / 24.0 for c in cut)
    S["T"] = end; S["C"] = end + title_s
    L = end + title_s + credits_s
    mix = np.zeros((T(L + 3), 2))
    place(mix, bed("room", L, 0), 0.0)
    fx = np.zeros_like(mix); log = []
    for t, snd, g, p, sid in events(S):
        place(fx, span(snd, p) if p else snd, t, gain=db(g)); log.append({"t": round(t, 2), "shot": sid, "gain": g})
    mus = stereo(read_wav(out + ".music.wav")) if os.path.exists(out + ".music.wav") and "--remusic" not in sys.argv else score(L, out + ".music.wav", S)
    mix = mix + fx * db(4.0)
    mix[:len(mus)] += mus[:len(mix)] * db(-2.0)
    mix = mix[:T(L)]
    mix = fade(mix, 0.5, 3.0)
    y, rep = master(mix, target_lufs=-16.0, ceil_dbtp=-1.5)
    write_wav(out, y)
    json.dump({"master": rep, "length_s": L, "lufs": round(float(lufs(y)), 2), "tp": round(float(true_peak_db(y)), 2), "events": log}, open(out + ".json", "w"), indent=1)
    print("sound: %.1f s, %.1f LUFS, TP %.1f dBTP, %d effects" % (L, lufs(y), true_peak_db(y), len(log)))

if __name__ == "__main__":
    main()
