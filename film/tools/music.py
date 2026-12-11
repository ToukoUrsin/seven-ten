#!/usr/bin/env python3
"""A dark, restrained film score synthesised in numpy from a cue sheet. No samples, no models, no licence questions.

    python3 music.py cue.json out.wav            # writes out.wav (48 kHz stereo float32) and out.json (grid, report)

cue.json:
  {"bpm": 72, "length_s": 40, "key": "D minor", "seed": 1,
   "progression": ["i", "VI", "III", "VII"],            # optional; one chord per "chord_bars" bars (default 2)
   "sections": [{"at": 0, "kind": "drone"}, {"at": 8, "kind": "pulse"}, {"at": 20, "kind": "build"},
                {"at": 28, "kind": "drop"}, {"at": 36, "kind": "out"}],
   "hits": [12.0, 28.0]}
Kinds: drone (pad, sub, sparse felt piano), pulse (+ soft low pulse on eighths, piano arpeggio), build (pad opens,
pulse doubles, riser and reverse swell into the next section), drop (THE peak: sub hit, the music full, a bright
shimmer, piano chord), hit (one sub hit, nothing else changes), out (everything thins and rings out to the end).
The beat grid is anchored on the first drop (else the first hit), so the drop is a downbeat and lands on its time to
the sample. A short breath of silence before each drop makes the return land. "hits" add a sub hit at each time.
Optional per section: "level" (dB, default 0).
"""
import json, sys, time
import numpy as np
from scipy.signal import sawtooth, stft, istft
sys.path.insert(0, __import__("os").path.dirname(__file__))
from audiolib import (SR, db, rng, filt, fade, curve, reverb_ir, convolve, pan, place, stereo, write_wav, lufs,
                      true_peak_db, lra, short_term, limit, dump)

NOTE = {"C": 0, "C#": 1, "Db": 1, "D": 2, "D#": 3, "Eb": 3, "E": 4, "F": 5, "F#": 6, "Gb": 6, "G": 7, "G#": 8,
        "Ab": 8, "A": 9, "A#": 10, "Bb": 10, "B": 11}
# chord tones in semitones above the key's root (natural minor / major)
ROMAN_MIN = {"i": [0, 3, 7], "ii": [2, 5, 8], "III": [3, 7, 10], "iv": [5, 8, 12], "v": [7, 10, 14], "V": [7, 11, 14],
             "VI": [-4, 0, 3], "VII": [-2, 2, 5], "isus": [0, 5, 7], "iadd9": [0, 3, 7, 14]}
ROMAN_MAJ = {"I": [0, 4, 7], "ii": [2, 5, 9], "iii": [4, 7, 11], "IV": [5, 9, 12], "V": [7, 11, 14], "vi": [-3, 0, 4],
             "Isus": [0, 5, 7]}
LAYERS = ("gain", "pad", "bright", "high", "sub", "air", "pulse", "kick", "piano", "shimmer")
# per kind: target level 0..1 of each layer (pad brightness in "bright")
KIND = {
    "drone": dict(gain=-4.0, pad=0.75, bright=0.0, high=0.0, sub=0.55, air=0.5, pulse=0.0, kick=0.0, piano=0.35, shimmer=0.0),
    "pulse": dict(gain=-2.0, pad=0.7, bright=0.2, high=0.12, sub=0.5, air=0.4, pulse=0.75, kick=0.0, piano=0.6, shimmer=0.0),
    "build": dict(gain=2.0, pad=1.0, bright=0.9, high=0.8, sub=0.6, air=0.55, pulse=1.0, kick=0.55, piano=0.7, shimmer=0.15),
    "drop": dict(gain=0.0, pad=1.0, bright=1.0, high=1.0, sub=1.0, air=0.5, pulse=1.0, kick=0.7, piano=1.0, shimmer=1.0),
    "out": dict(gain=0.0, pad=0.0, bright=0.0, high=0.0, sub=0.0, air=0.0, pulse=0.0, kick=0.0, piano=0.0, shimmer=0.0),
}


def midi_hz(m):
    return 440.0 * 2 ** ((m - 69) / 12)


# ---------------------------------------------------------------- instruments
def felt_piano(f, vel, dur, seed):
    """A felt (muted) upright: stiff-string partials with frequency-dependent two-stage decay, two detuned strings
    per note, a soft felt hammer (slow 5-9 ms attack, few upper partials) and a little key-and-felt thump."""
    r = rng(seed)
    rel = 0.35
    n = int((dur + rel) * SR)
    t = np.arange(n) / SR
    B = 0.00012 * (f / 130.0) ** 0.8
    tau0 = 3.6 * (130.0 / f) ** 0.55
    y = np.zeros(n)
    k = 1
    bright = 0.55 - 0.3 * vel
    while True:
        fk = k * f * np.sqrt(1 + B * k * k)
        if fk > min(9000, f * 18) or k > 24:
            break
        a = k ** -1.1 * np.exp(-(k - 1) * bright)
        tau = tau0 / (1 + 0.45 * (k - 1) * (f / 260.0) ** 0.3)
        env = 0.72 * np.exp(-t / (tau * 0.22)) + 0.28 * np.exp(-t / (tau * 1.8))
        det = fk * (0.0006 + 0.0004 * r.random())
        ph = r.random(2) * 2 * np.pi
        y += a * env * (np.sin(2 * np.pi * (fk - det) * t + ph[0]) + np.sin(2 * np.pi * (fk + det) * t + ph[1])) * 0.5
        k += 1
    att = int((0.005 + 0.004 * (1 - vel)) * SR)
    y[:att] *= np.sin(np.linspace(0, np.pi / 2, att)) ** 2
    m = int(0.045 * SR)
    thump = filt(r.standard_normal(m), 60, min(1800, 4 * f + 300)) * np.exp(-np.arange(m) / SR * 90)
    y[:m] += thump * 0.05 * (0.5 + vel)
    d = int(dur * SR)
    y[d:] *= np.exp(-(np.arange(n - d) / SR) / 0.07)        # the damper
    y = filt(y, None, 1400 + 2600 * vel + 2 * f)             # the felt
    return y * vel


def saw_voice(f, n, r, det_c=7.0):
    t = np.arange(n) / SR
    out = np.zeros((n, 2))
    for i, c in enumerate((-det_c, 0.0, det_c)):
        ff = f * 2 ** (c / 1200) * (1 + 0.0015 * np.sin(2 * np.pi * (0.13 + 0.07 * r.random()) * t + r.random() * 6))
        ph = np.cumsum(ff) / SR + r.random()
        s = sawtooth(2 * np.pi * ph)
        p = (-0.85, 0.0, 0.85)[i]
        out += pan(s, p) * (0.7 if c else 1.0)
    out += stereo(np.sin(2 * np.pi * f * t)) * 1.2
    return out


def sub_hit(seed, size=1.0):
    """A cinematic low impact: a pitched-down sine body, a felt-mallet thump and a slightly saturated tail so a
    laptop speaker still hears it."""
    r = rng("hit" + str(seed))
    n = int(4.5 * SR)
    t = np.arange(n) / SR
    f = 38 + 55 * np.exp(-t * 18)
    body = np.sin(2 * np.pi * np.cumsum(f) / SR) * (np.exp(-t / 1.1) * 0.85 + 0.15 * np.exp(-t / 0.15))
    body = np.tanh(body * 1.8) / np.tanh(1.8)
    m = int(0.12 * SR)
    thump = filt(r.standard_normal(m), 40, 260, 4) * np.exp(-np.arange(m) / SR * 40) * 0.9
    mid = np.sin(2 * np.pi * 96 * t) * np.exp(-t / 0.25) * 0.35
    y = body + mid
    y[:m] += thump
    y[:int(0.002 * SR)] *= np.linspace(0, 1, int(0.002 * SR))
    return y * size


def shimmer(chord_hz, seed, dur=6.0):
    """A bright cloud on the peak: small bell grains on the chord tones three and four octaves up, densest at the
    start, panned wide, each with glassy partials."""
    r = rng("shim" + str(seed))
    n = int(dur * SR)
    out = np.zeros((n, 2))
    g = 0
    tt = 0.0
    while tt < dur - 1.0:
        f = chord_hz[r.integers(len(chord_hz))] * (8 if r.random() < 0.6 else 16)
        while f > 5000:
            f /= 2
        m = int(1.4 * SR)
        t = np.arange(m) / SR
        s = np.zeros(m)
        for ratio, a, d in ((1.0, 1.0, 1.1), (2.0, 0.4, 0.5), (3.01, 0.22, 0.3), (4.17, 0.12, 0.18)):
            s += a * np.sin(2 * np.pi * f * ratio * t + r.random() * 6) * np.exp(-t / d)
        s[:int(0.004 * SR)] *= np.linspace(0, 1, int(0.004 * SR))
        lev = np.exp(-tt / 2.2) * r.uniform(0.4, 1.0)
        place(out, pan(s, r.uniform(-0.85, 0.85)) * lev, tt)
        tt += r.exponential(0.07 + 0.08 * tt)
        g += 1
    return out


def stft_sweep(n, f0, f1, seed, bw_oct=0.6, curve_pow=2.0):
    """Noise whose pass band rises from f0 to f1 over n samples (a riser), by masking its STFT."""
    r = rng("sweep" + str(seed))
    x = r.standard_normal(n)
    nper = 2048
    fr, tt, Z = stft(x, SR, nperseg=nper)
    u = np.clip(tt / (n / SR), 0, 1) ** curve_pow
    fc = f0 * (f1 / f0) ** u
    lf = np.log2(np.maximum(fr, 1))[:, None]
    mask = np.exp(-0.5 * ((lf - np.log2(fc)[None, :]) / bw_oct) ** 2)
    _, y = istft(Z * mask, SR, nperseg=nper)
    return y[:n]


# ---------------------------------------------------------------- the score
def parse_key(key):
    name, mode = (key.split() + ["minor"])[:2]
    pc = NOTE[name]
    return pc, mode.lower().startswith("min")


def build(cue):
    t_start = time.time()
    bpm = float(cue.get("bpm", 72))
    L = float(cue["length_s"])
    n = int(round(L * SR))
    seed = cue.get("seed", 1)
    beat = 60.0 / bpm
    bar = 4 * beat
    pc, minor = parse_key(cue.get("key", "D minor"))
    roman = ROMAN_MIN if minor else ROMAN_MAJ
    prog = cue.get("progression") or (["i", "VI", "III", "VII"] if minor else ["I", "vi", "IV", "V"])
    chord_bars = int(cue.get("chord_bars", 2))
    root = 36 + pc                                  # C2-based octave for the bass
    secs = sorted(cue["sections"], key=lambda s: s["at"])
    hits = sorted(float(h) for h in cue.get("hits", []))
    drops = [s["at"] for s in secs if s["kind"] == "drop"]
    anchor = drops[0] if drops else (hits[0] if hits else 0.0)
    first_bar = -int(np.ceil(anchor / bar)) - 1
    bars = []
    b = first_bar
    while anchor + b * bar < L + bar:
        t0 = anchor + b * bar
        ci = (b // chord_bars) % len(prog)
        bars.append({"bar": b, "t": round(t0, 4), "chord": prog[ci]})
        b += 1

    # ---- layer level curves from the sections (1.2 s crossfades; drop is instant; out fades to its end)
    lv = {k: [] for k in LAYERS}
    for i, s in enumerate(secs):
        kind = s["kind"]
        if kind == "hit":
            continue
        tgt = KIND[kind]
        gain = db(s.get("level", 0.0))
        nxt = next((x["at"] for x in secs[i + 1:] if x["kind"] != "hit"), L)
        xf = 0.02 if kind == "drop" else (min(nxt - s["at"], L - s["at"]) if kind == "out" else 1.2)
        for k in LAYERS:
            v = tgt[k] * (gain if k not in ("bright", "gain") else 1.0)
            if kind == "out" and k == "gain":
                v = lv[k][-1][1] if lv[k] else 0.0
            if kind == "build" and k in ("gain", "bright", "high", "pad", "kick", "piano", "air", "pulse"):   # a build grows across itself, late
                prev = lv[k][-1][1] if lv[k] else 0.0
                span = nxt - 0.4 - s["at"]
                lv[k] += [(s["at"] + span * f, prev + (v - prev) * f ** 2.2) for f in np.linspace(0, 1, 9)]
            else:
                prev = lv[k][-1][1] if lv[k] else 0.0
                lv[k] += [(s["at"], prev), (s["at"] + xf, v)]
    for k in LAYERS:
        if not lv[k]:
            lv[k] = [(0, 0)]
        lv[k] = [(0, lv[k][0][1] if lv[k][0][0] <= 0 else 0.0)] + lv[k] + [(L + 10, lv[k][-1][1])]
    C = {k: curve(n, lv[k]) for k in LAYERS}
    C["gain"] = db(C["gain"])
    # the breath before each drop: everything but the riser and the reverse swell drops out for a moment
    breath = np.ones(n)
    for d in drops:
        a, b_ = int((d - 0.42) * SR), int(d * SR)
        if a > 0:
            w = np.ones(n)
            f_ = int(0.07 * SR)
            w[a:b_] = 0.0
            w[a:a + f_] = np.cos(np.linspace(0, np.pi / 2, f_)) ** 2
            breath *= w
    sec_at = lambda t: max([s for s in secs if s["at"] <= t and s["kind"] != "hit"] or [secs[0]], key=lambda s: s["at"])["kind"]

    dry = {k: np.zeros((n, 2)) for k in ("pad", "high", "sub", "air", "pulse", "kick", "piano", "shimmer", "hits", "riser")}

    # ---- pad: detuned saws per chord, a dark and a bright filtered copy mixed by the "bright" curve
    r = rng("pad%s" % seed)
    groups = []
    for bb in bars:
        if (bb["bar"] - first_bar) % chord_bars == 0 or not groups:
            groups.append([bb["t"], bb["t"] + bar, bb["chord"]])
        else:
            groups[-1][1] = bb["t"] + bar
    pad = np.zeros((n, 2))
    for t0, t1, ch in groups:
        tones = roman[ch]
        notes = [root + 12 + tones[0]] + [root + 24 + x for x in tones] + [root + 36 + tones[1 if len(tones) > 1 else 0]]
        t0c, t1c = max(t0 - 0.6, 0), min(t1 + 1.8, L + 2)
        m = int((t1c - t0c) * SR)
        if m <= 0:
            continue
        seg = np.zeros((m, 2))
        for j, note in enumerate(notes):
            seg += saw_voice(midi_hz(note), m, r) * (0.55 if j == 0 else 0.32 if j < 4 else 0.18)
        env = np.ones(m)
        a, rl = min(int(1.6 * SR), m // 2), min(int(2.4 * SR), m // 2)
        env[:a] = np.sin(np.linspace(0, np.pi / 2, a)) ** 2
        env[-rl:] *= np.cos(np.linspace(0, np.pi / 2, rl)) ** 2
        place(pad, seg * env[:, None], t0c)
    pad_dark = filt(filt(pad, None, 700, 2), 90, None, 2)
    pad_bright = filt(filt(pad, None, 3200, 2), 110, None, 2)
    bmix = C["bright"][:, None]
    breathe = 1 + 0.12 * np.sin(2 * np.pi * 0.09 * np.arange(n) / SR)[:, None]
    dry["pad"] = (pad_dark * (1 - bmix) + pad_bright * bmix * 0.6) * C["pad"][:, None] * breathe * 0.2
    # high strings: the chord an octave up, soft additive tones with slow bowing swells, wide
    r = rng("high%s" % seed)
    hi = np.zeros((n, 2))
    for t0, t1, ch in groups:
        t0c, t1c = max(t0 - 0.8, 0), min(t1 + 2.0, L + 2)
        m = int((t1c - t0c) * SR)
        if m <= 0:
            continue
        tt = np.arange(m) / SR
        seg = np.zeros((m, 2))
        for j, x in enumerate(roman[ch] + [roman[ch][0] + 12]):
            f = midi_hz(root + 36 + x)
            vib = 1 + 0.0025 * np.sin(2 * np.pi * (4.6 + 0.4 * r.random()) * tt + r.random() * 6) * np.minimum(1, tt / 1.5)
            ph = np.cumsum(f * vib) / SR
            s = sum((0.9 ** h) / h * np.sin(2 * np.pi * h * ph + r.random() * 6) for h in range(1, 7))
            seg += pan(s, (-0.7, 0.7, -0.3, 0.3)[j % 4]) * 0.25
        env = np.ones(m)
        a, rl = min(int(2.2 * SR), m // 2), min(int(2.6 * SR), m // 2)
        env[:a] = np.sin(np.linspace(0, np.pi / 2, a)) ** 2
        env[-rl:] *= np.cos(np.linspace(0, np.pi / 2, rl)) ** 2
        place(hi, seg * env[:, None], t0c)
    dry["high"] = filt(hi, 200, 5000, 2) * C["high"][:, None] * 0.16

    # ---- sub drone: root an octave and two octaves down, slow swell
    t = np.arange(n) / SR
    f_sub = np.zeros(n)
    for t0, t1, ch in groups:
        a, b_ = int(max(t0, 0) * SR), int(min(t1, L) * SR)
        f_sub[a:b_] = midi_hz(root + roman[ch][0] - 12 + (12 if roman[ch][0] < -2 else 0))
    f_sub[f_sub == 0] = midi_hz(root - 12)
    f_sub = filt(f_sub, None, 3.0, 1)                  # glide between chords
    ph = np.cumsum(f_sub) / SR
    sub = 0.8 * np.sin(2 * np.pi * ph) + 0.35 * np.sin(4 * np.pi * ph) + 0.08 * np.sin(6 * np.pi * ph)
    dry["sub"] = stereo(sub * C["sub"] * 0.13)

    # ---- air: high filtered noise breathing in the room (gives the space its size)
    r = rng("air%s" % seed)
    air = np.stack([filt(r.standard_normal(n), 3000, 14000), filt(r.standard_normal(n), 3000, 14000)], 1)
    air *= (0.6 + 0.4 * np.sin(2 * np.pi * 0.05 * t + 1.3) ** 2)[:, None]
    dry["air"] = air * C["air"][:, None] * 0.02

    # ---- pulse (soft low synth on eighths) and the felt kick
    r = rng("pulse%s" % seed)
    k = 0
    eighth = beat / 2
    tk = anchor - np.ceil(anchor / eighth) * eighth
    while tk < L:
        if tk >= 0:
            i = int(tk * SR)
            lvp = C["pulse"][min(i, n - 1)]
            kind = sec_at(tk)
            bi = max([bb for bb in bars if bb["t"] <= tk + 1e-6] or [bars[0]], key=lambda x: x["t"])
            chord = roman[bi["chord"]]
            pos = int(round((tk - anchor) / eighth)) % 8
            if lvp > 0.01:
                note = root + chord[0] + (12 if pos % 2 else 0)
                f = midi_hz(note)
                m = int(0.42 * SR)
                tt = np.arange(m) / SR
                s = np.sin(2 * np.pi * f * tt) + 0.5 * sawtooth(2 * np.pi * f * tt + 0.3) * np.exp(-tt * 18)
                s *= np.exp(-tt / (0.16 if pos % 2 else 0.22))
                s[:int(0.006 * SR)] *= np.linspace(0, 1, int(0.006 * SR))
                s = filt(s, None, 380 + 600 * C["bright"][min(i, n - 1)])
                acc = (1.0 if pos == 0 else 0.8 if pos == 4 else 0.62 if pos % 2 == 0 else 0.5) * r.uniform(0.9, 1.0)
                place(dry["pulse"], pan(s, 0.15 * np.sin(k)) * acc * lvp * 0.33, tk + r.normal(0, 0.003))
                # the build doubles to sixteenths in its last bar
                if kind == "build":
                    nxt_drop = min([d for d in drops if d > tk] or [L + 99])
                    if nxt_drop - tk <= bar + 1e-6 and nxt_drop - tk > eighth / 2 + 0.43:
                        place(dry["pulse"], pan(s, -0.1) * acc * lvp * 0.22, tk + eighth / 2)
            lk = C["kick"][min(i, n - 1)]
            if lk > 0.01 and pos in (0, 4):
                m = int(0.5 * SR)
                tt = np.arange(m) / SR
                fk = 46 + 40 * np.exp(-tt * 30)
                kk = np.sin(2 * np.pi * np.cumsum(fk) / SR) * np.exp(-tt / 0.2)
                kk[:int(0.012 * SR)] += filt(r.standard_normal(int(0.012 * SR)), 200, 2000) * 0.06
                place(dry["kick"], stereo(kk) * lk * (1 if pos == 0 else 0.75) * 0.42, tk)
        tk += eighth
        k += 1

    # ---- felt piano: sparse in a drone, an arpeggio in a pulse, wider and higher in a build/drop, a last note out
    r = rng("piano%s" % seed)
    motif = [0, 2, 1, 2, 3, 2, 1, 2]           # indexes into the chord tones (3 = the octave)
    notes_log = []
    tk = anchor - np.ceil(anchor / eighth) * eighth
    while tk < L - 0.5:
        if tk >= 0:
            i = int(tk * SR)
            lvp = C["piano"][min(i, n - 1)]
            kind = sec_at(tk)
            pos = int(round((tk - anchor) / eighth)) % 16
            bi = max([bb for bb in bars if bb["t"] <= tk + 1e-6] or [bars[0]], key=lambda x: x["t"])
            chord = roman[bi["chord"]]
            play = {"drone": pos in (0, 6, 11), "pulse": pos % 2 == 0 or pos in (7, 13),
                    "build": pos % 2 == 0 or pos in (3, 7, 11, 15), "drop": True}.get(kind, False)
            if kind == "drop" and tk - min([d for d in drops if d <= tk] or [0]) > 4 * bar:
                play = pos % 2 == 0
            nd = min([d for d in drops if d > tk] or [L + 99])
            if kind == "build" and nd - tk <= bar + 1e-6:
                play = True                       # the last bar of a build: every eighth
            if play and lvp > 0.02 and r.random() > 0.08:
                idx = motif[pos % 8]
                tones = chord + [chord[0] + 12]
                octave = 60 if kind in ("drone", "pulse") else 72 if pos % 4 else 60
                note = root - 36 + octave + tones[idx] + (12 if pos >= 8 and kind != "drone" else 0)
                while note > 84:
                    note -= 12
                vel = np.clip(r.uniform(0.35, 0.55) + 0.25 * lvp, 0, 1)
                dur = beat * (2.5 if kind == "drone" else 1.2)
                y = felt_piano(midi_hz(note), vel, dur, (seed, round(tk, 3)))
                place(dry["piano"], pan(y, np.clip((note - 66) / 18, -0.75, 0.75)) * lvp * 0.3, tk + r.normal(0.006, 0.008))
                notes_log.append([round(tk, 3), note])
        tk += eighth
    # drop and out: a low chord on the downbeat, the tonic alone to finish
    for s in secs:
        if s["kind"] == "drop":
            for j, off in enumerate([-24, -12, -12 + 7, 0]):
                y = felt_piano(midi_hz(root + 24 + off), 0.9, bar * 1.5, ("dropchord", s["at"], j))
                place(dry["piano"], pan(y, -0.3 + 0.2 * j) * 0.24, s["at"] + 0.012 * j)
        if s["kind"] == "out":
            tl = s["at"] + min(beat, max(0.0, (L - s["at"]) * 0.15))
            for j, off in enumerate([0, 12, 19]):
                y = felt_piano(midi_hz(root + 24 + off), 0.45 - 0.08 * j, L - tl, ("outnote", j))
                place(dry["piano"], pan(y, -0.15 + 0.15 * j) * 0.2, tl + 0.35 * j)

    # ---- hits, the peak's shimmer, risers and reverse swells
    hit_times = sorted(set([round(h, 4) for h in hits] + [round(s["at"], 4) for s in secs if s["kind"] in ("drop", "hit")]))
    for h in hit_times:
        size = 1.0 if h in [round(d, 4) for d in drops] else 0.7
        place(dry["hits"], stereo(sub_hit(h, size)) * 0.5, h)
    ir = reverb_ir(3.4, "hall%s" % seed, damp=0.6)
    ir_long = reverb_ir(6.5, "long%s" % seed, damp=0.35)
    for d in drops:
        bi = max([bb for bb in bars if bb["t"] <= d + 1e-6], key=lambda x: x["t"])
        ch = [midi_hz(root + x) for x in roman[bi["chord"]]]
        place(dry["shimmer"], shimmer(ch, d, 7.0) * 0.16, d + 0.02)
    for i, s in enumerate(secs):
        if s["kind"] != "build":
            continue
        end = next((x["at"] for x in secs[i + 1:] if x["kind"] != "hit"), L)
        dur = min(end - s["at"], 8 * beat)
        m = int(dur * SR)
        rz = stft_sweep(m, 250, 7000, ("riser", s["at"]), 0.5, 2.2)
        rz2 = stft_sweep(m, 300, 6000, ("riser2", s["at"]), 0.5, 2.2)
        tt = np.arange(m) / SR
        env = (tt / dur) ** 1.9
        # a rising tone under the noise (an octave and a fifth), with a tremolo that speeds up
        fz = midi_hz(root + 24) * 2 ** (1.58 * (tt / dur) ** 1.8)
        trem = 0.75 + 0.25 * np.sin(2 * np.pi * np.cumsum(2 + 14 * (tt / dur) ** 2) / SR)
        tone = np.sin(2 * np.pi * np.cumsum(fz) / SR) * trem
        ris = np.stack([rz, rz2], 1) / (np.std(rz) + 1e-9) * 0.07 + stereo(tone) * 0.04
        ris *= env[:, None]
        ris[-int(0.01 * SR):] *= np.linspace(1, 0, int(0.01 * SR))[:, None]
        place(dry["riser"], ris, end - dur)
        # reverse swell: the drop's own reverb, backwards, ending on the hit
        hit = stereo(sub_hit(end, 1.0)[:int(1.0 * SR)])
        pno = stereo(felt_piano(midi_hz(root + 24), 0.9, 1.0, "sw"))[:len(hit)]
        hit = filt(hit, 120, None)
        hit[:len(pno)] += pno
        sw = convolve(hit, ir, full=True)[::-1]
        sw = sw[-int(2.2 * SR):] if len(sw) > 2.2 * SR else sw
        sw = sw / (np.abs(sw).max() + 1e-9) * 0.25
        sw[-int(0.004 * SR):] *= np.linspace(1, 0, int(0.004 * SR))[:, None]
        place(dry["riser"], sw, end - len(sw) / SR)

    # ---- the room: sends to a hall and a long hall
    for k_ in ("pad", "high", "pulse", "kick", "piano", "shimmer", "sub", "air"):
        if k_ not in ("riser", "hits"):
            dry[k_] *= breath[:, None]
    send = {"piano": (0.6, 0.2), "pad": (0.25, 0.3), "high": (0.4, 0.5), "pulse": (0.22, 0.0), "kick": (0.12, 0.0),
            "shimmer": (0.5, 0.9), "hits": (0.35, 0.2), "air": (0.3, 0.3)}
    hall_in = sum(dry[k_] * a for k_, (a, _) in send.items())
    long_in = sum(dry[k_] * b_ for k_, (_, b_) in send.items())
    wet = (convolve(hall_in, ir) * 0.32 + convolve(long_in, ir_long) * 0.28) * breath[:, None]
    mix = (sum(dry.values()) + wet) * C["gain"][:, None]
    mix = filt(mix, 28, None, 2)
    end_fade = curve(n, [(0, 1), (L - 0.06, 1), (L, 0)])
    start_fade = curve(n, [(0, 0), (0.05, 1), (L + 1, 1)])
    mix *= (end_fade * start_fade)[:, None]
    # level the bed: -18 LUFS integrated, true peak under -2 dBTP (the mix sets the final level)
    g = -18.0 - lufs(mix)
    mix, red = limit(mix * db(g), -2.0)
    st_t, st_l = short_term(mix, 3.0, 1.0)
    info = {
        "bpm": bpm, "beat_s": round(beat, 5), "bar_s": round(bar, 5), "anchor_s": anchor, "key": cue.get("key", "D minor"),
        "bars": bars, "hits": hit_times, "drops": drops, "sections": secs,
        "lufs": round(lufs(mix), 2), "true_peak_dbtp": round(true_peak_db(mix), 2), "lra": round(lra(mix), 1),
        "limiter_max_reduction_db": round(red, 2),
        "short_term_lufs": [[round(a, 1), round(float(b_), 1)] for a, b_ in zip(st_t, st_l)],
        "piano_notes": len(notes_log), "seconds_to_make": round(time.time() - t_start, 1),
    }
    return mix, info, {k_: v for k_, v in dry.items()}


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(2)
    cue = json.load(open(sys.argv[1]))
    out = sys.argv[2]
    mix, info, stems = build(cue)
    write_wav(out, mix, bits=32)
    if "--stems" in sys.argv:
        for k, v in stems.items():
            write_wav(out.replace(".wav", ".%s.wav" % k), v, bits=32)
    dump(out.replace(".wav", ".json"), info)
    print("music: %s  %.1f s  %.1f LUFS  true peak %.1f dBTP  LRA %.1f  limiter %.1f dB  (%.1f s to make)" % (
        out, len(mix) / SR, info["lufs"], info["true_peak_dbtp"], info["lra"], info["limiter_max_reduction_db"],
        info["seconds_to_make"]))


if __name__ == "__main__":
    main()
