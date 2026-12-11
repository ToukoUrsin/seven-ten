"""audiolib: shared audio helpers: wav io, filters, loudness (numpy/scipy only)."""
import json, struct, wave, zlib
import numpy as np
from scipy.signal import butter, sosfilt, lfilter, resample_poly, fftconvolve
from scipy.ndimage import minimum_filter1d, uniform_filter1d

SR = 48000


def db(x):
    return 10 ** (np.asarray(x, dtype=float) / 20.0)


def rng(seed):
    return np.random.default_rng(zlib.crc32(str(seed).encode()))


# ---------------------------------------------------------------- wav io
def read_wav(path, sr=SR):
    """Any PCM 8/16/24/32-bit or float32/64 WAV -> float64 (n,) or (n, ch), resampled to sr."""
    with open(path, "rb") as f:
        data = f.read()
    assert data[:4] == b"RIFF" and data[8:12] == b"WAVE", path
    i, fmt, raw = 12, None, None
    while i + 8 <= len(data):
        cid, size = data[i:i + 4], struct.unpack("<I", data[i + 4:i + 8])[0]
        body = data[i + 8:i + 8 + size]
        if cid == b"fmt ":
            tag, ch, rate, _, _, bits = struct.unpack("<HHIIHH", body[:16])
            if tag == 0xFFFE:
                tag = struct.unpack("<H", body[24:26])[0]
            fmt = (tag, ch, rate, bits)
        elif cid == b"data":
            raw = body
        i += 8 + size + (size & 1)
    tag, ch, rate, bits = fmt
    if tag == 3:
        x = np.frombuffer(raw, "<f4" if bits == 32 else "<f8").astype(np.float64)
    elif bits == 16:
        x = np.frombuffer(raw, "<i2") / 32768.0
    elif bits == 24:
        b = np.frombuffer(raw[:len(raw) // 3 * 3], np.uint8).reshape(-1, 3)
        v = (b[:, 0].astype(np.int32) | (b[:, 1].astype(np.int32) << 8) | (b[:, 2].astype(np.int32) << 16))
        v = np.where(v >= 1 << 23, v - (1 << 24), v)
        x = v / float(1 << 23)
    elif bits == 32:
        x = np.frombuffer(raw, "<i4") / 2147483648.0
    elif bits == 8:
        x = (np.frombuffer(raw, np.uint8) - 128) / 128.0
    else:
        raise ValueError("unsupported wav %s" % (fmt,))
    x = x[:len(x) // ch * ch].reshape(-1, ch)
    if rate != sr:
        from math import gcd
        g = gcd(rate, sr)
        x = resample_poly(x, sr // g, rate // g, axis=0)
    return x[:, 0] if ch == 1 else x


def write_wav(path, x, sr=SR, bits=24):
    """bits 16/24 = PCM with TPDF dither, 32 = float32."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    ch = x.shape[1]
    if bits == 32:
        raw, tag, bps = x.astype("<f4").tobytes(), 3, 4
    else:
        full = (1 << (bits - 1)) - 1
        d = rng(path).random(x.shape) - rng(str(path) + "b").random(x.shape)
        v = np.clip(np.round(x * full + d), -full - 1, full).astype(np.int32)
        if bits == 16:
            raw = v.astype("<i2").tobytes()
        else:
            u = (v.reshape(-1) & 0xFFFFFF).astype("<u4").view(np.uint8).reshape(-1, 4)[:, :3]
            raw = u.tobytes()
        tag, bps = 1, bits // 8
    hdr = struct.pack("<4sI4s4sIHHIIHH4sI", b"RIFF", 36 + len(raw), b"WAVE", b"fmt ", 16, tag, ch, sr,
                      sr * ch * bps, ch * bps, bps * 8, b"data", len(raw))
    with open(path, "wb") as f:
        f.write(hdr + raw)


def stereo(x):
    return np.stack([x, x], 1) if x.ndim == 1 else x


def place(buf, x, t, gain=1.0):
    """Add x into buf starting at t seconds (negative t trims the head)."""
    k = int(round(t * SR))
    if k < 0:
        x, k = x[-k:], 0
    m = min(len(x), len(buf) - k)
    if m > 0:
        buf[k:k + m] += x[:m] * gain


# ---------------------------------------------------------------- loudness (ITU-R BS.1770-4 / EBU R128)
_KW = ((np.array([1.53512485958697, -2.69169618940638, 1.19839281085285]), np.array([1.0, -1.69065929318241, 0.73248077421585])),
       (np.array([1.0, -2.0, 1.0]), np.array([1.0, -1.99004745483398, 0.99007225036621])))


def _kweight(x):
    for b, a in _KW:
        x = lfilter(b, a, x, axis=0)
    return x


def _block_power(x, win=0.4, hop=0.1):
    x = stereo(np.asarray(x, dtype=np.float64))
    z = _kweight(x) ** 2
    c = np.concatenate([np.zeros((1, z.shape[1])), np.cumsum(z, 0)])
    w, h = int(win * SR), int(hop * SR)
    if len(z) < w:
        return np.array([z.mean(0).sum()]), np.array([0.0])
    starts = np.arange(0, len(z) - w + 1, h)
    p = ((c[starts + w] - c[starts]) / w).sum(1)
    return p, starts / SR


def lufs(x):
    """Integrated loudness, gated (abs -70 LUFS, rel -10 LU)."""
    p, _ = _block_power(x)
    l = -0.691 + 10 * np.log10(p + 1e-20)
    p = p[l > -70]
    if not len(p):
        return -70.0
    rel = -0.691 + 10 * np.log10(p.mean()) - 10
    p2 = p[-0.691 + 10 * np.log10(p) > rel]
    return float(-0.691 + 10 * np.log10(p2.mean()))


def short_term(x, win=3.0, hop=0.5):
    """(times at window centre, short-term LUFS) for a loudness-over-time picture."""
    p, t = _block_power(x, win, hop)
    return t + win / 2, -0.691 + 10 * np.log10(p + 1e-20)


def lra(x):
    """Loudness range (EBU Tech 3342): 10th..95th percentile of gated short-term loudness."""
    _, s = short_term(x, 3.0, 0.1)
    s = s[s > -70]
    if not len(s):
        return 0.0
    p = 10 ** ((s + 0.691) / 10)
    rel = -0.691 + 10 * np.log10(p.mean()) - 20
    s = s[s > rel]
    return float(np.percentile(s, 95) - np.percentile(s, 10))


def true_peak_db(x):
    return float(20 * np.log10(np.abs(resample_poly(stereo(x), 4, 1, axis=0)).max() + 1e-12))


def sample_peak_db(x):
    return float(20 * np.log10(np.abs(x).max() + 1e-12))


def limit(x, ceil_db=-1.0, release_db_s=60.0, look_ms=5.0):
    """Look-ahead true-peak limiter: 4x oversampled detection, gain smoothed so it never overshoots.
    Returns (y, max gain reduction dB)."""
    x = stereo(x)
    pk = np.abs(resample_poly(x, 4, 1, axis=0)).max(1)
    pk = np.pad(pk, (0, max(0, len(x) * 4 - len(pk))))[:len(x) * 4].reshape(len(x), 4).max(1)
    need = np.minimum(1.0, db(ceil_db) / np.maximum(pk, 1e-9))
    if need.min() >= 1.0:
        return x.copy(), 0.0
    blk = 16
    nb = -(-len(x) // blk)
    nd = np.ones(nb * blk)
    nd[:len(x)] = need
    gb = 20 * np.log10(nd.reshape(nb, blk).min(1))
    look = max(1, int(look_ms / 1000 * SR / blk))
    gb = minimum_filter1d(gb, size=2 * look + 1, mode="nearest")
    step, y, out = release_db_s * blk / SR, 0.0, np.empty(nb)
    for i, v in enumerate(gb.tolist()):
        y = min(v, y + step)
        out[i] = y
    g = uniform_filter1d(np.repeat(out, blk)[:len(x)], size=look * blk, mode="nearest")
    g = np.minimum(g, 20 * np.log10(need) + 0.0)  # belt and braces at the exact peak
    return x * db(g)[:, None], float(-g.min())


def soft_clip(x, knee_db=-6.0):
    """Gentle saturation above knee_db (4x oversampled): rounds off the few loudest transients (a sub hit) so the
    limiter after it has less to do. Below the knee nothing changes."""
    k = float(db(knee_db))
    up = resample_poly(stereo(x), 4, 1, axis=0)
    a = np.abs(up)
    over = a > k
    h = 1.0 - k
    up[over] = np.sign(up[over]) * (k + h * np.tanh((a[over] - k) / h))
    return resample_poly(up, 1, 4, axis=0)[:len(x)]


def master(x, target_lufs=-14.0, ceil_dbtp=-1.0, knee_db=-4.0):
    """Gain to target integrated loudness, a soft clip above knee_db (relative to the ceiling), then the
    true-peak limiter; iterate because both take a little loudness back. Returns (y, report)."""
    g = target_lufs - lufs(x)
    ceil = ceil_dbtp - 0.1
    for _ in range(6):
        y, red = limit(soft_clip(x * db(g - ceil_dbtp), knee_db) * db(ceil_dbtp), ceil)
        tp = true_peak_db(y)
        if tp > ceil_dbtp - 0.02:
            ceil -= tp - ceil_dbtp + 0.05
            continue
        err = target_lufs - lufs(y)
        if abs(err) < 0.05:
            break
        g += err
    pre_pk = true_peak_db(x * db(g))
    return y, {"soft_clip_and_limiter_peak_cut_db": round(pre_pk - true_peak_db(y), 2), "lufs": round(lufs(y), 2), "true_peak_dbtp": round(true_peak_db(y), 2), "lra": round(lra(y), 1),
               "gain_db": round(float(g), 2), "limiter_max_reduction_db": round(red, 2)}


# ---------------------------------------------------------------- filters, envelopes, space
def filt(x, lo=None, hi=None, order=2):
    if lo and hi:
        sos = butter(order, [lo, hi], "bandpass", fs=SR, output="sos")
    elif lo:
        sos = butter(order, lo, "highpass", fs=SR, output="sos")
    else:
        sos = butter(order, hi, "lowpass", fs=SR, output="sos")
    return sosfilt(sos, x, axis=0)


def fade(x, a_s, r_s):
    x = x.copy()
    a, r = int(a_s * SR), int(r_s * SR)
    sh = (slice(None),) + ((None,) if x.ndim == 2 else ())
    if a:
        x[:a] *= (np.sin(np.linspace(0, np.pi / 2, a)) ** 2)[sh]
    if r:
        x[-r:] *= (np.cos(np.linspace(0, np.pi / 2, r)) ** 2)[sh]
    return x


def auto(n, pts):
    """Automation in dB from [(t, db), ...] -> linear gain per sample (smooth in dB)."""
    pts = sorted(pts)
    t = np.arange(n) / SR
    return db(np.interp(t, [p[0] for p in pts], [p[1] for p in pts]))


def curve(n, pts):
    """Linear automation (any unit) from [(t, v), ...]."""
    pts = sorted(pts)
    return np.interp(np.arange(n) / SR, [p[0] for p in pts], [p[1] for p in pts])


def reverb_ir(seconds=3.0, seed="room", predelay=0.018, damp=0.55, width=1.0):
    """A synthetic stereo hall: decorrelated noise with a faster decay in the highs than the lows, a few early
    reflections, no metallic ring. damp 0..1 = how much darker the tail gets."""
    r = rng(seed)
    n = int(seconds * SR)
    t = np.arange(n) / SR
    ir = np.zeros((n, 2))
    bands = ((None, 500, 1.0), (500, 3000, 1 - 0.35 * damp), (3000, 12000, 1 - 0.7 * damp))
    for lo, hi, k in bands:
        for c in range(2):
            nz = filt(r.standard_normal(n), lo, hi)
            ir[:, c] += nz * np.exp(-t * 6.9 / (seconds * k))
    ir[:, 1] = ir[:, 1] * width + ir[:, 0] * (1 - width)
    ir *= np.minimum(1, t / 0.03)[:, None] ** 2          # tail builds in
    for d, g in ((0.007, 0.5), (0.011, 0.35), (0.017, 0.3), (0.023, 0.22)):
        k = int(d * SR)
        ir[k, 0] += g * r.choice([-1, 1]) * 8
        ir[int(k * 1.13), 1] += g * r.choice([-1, 1]) * 8
    ir = np.concatenate([np.zeros((int(predelay * SR), 2)), ir])
    return ir / np.sqrt((ir ** 2).sum(0).mean())


def convolve(x, ir, full=False):
    x = stereo(x)
    m = len(x) + len(ir) - 1 if full else len(x)
    y = np.stack([fftconvolve(x[:, c], ir[:, c])[:m] for c in range(2)], 1)
    return y


def pan(x, p):
    """Mono -> stereo, constant power, p in -1..1."""
    a = (p + 1) * np.pi / 4
    return np.stack([x * np.cos(a), x * np.sin(a)], 1) * np.sqrt(2)


def dump(path, obj):
    with open(path, "w") as f:
        json.dump(obj, f, indent=1)
        f.write("\n")
