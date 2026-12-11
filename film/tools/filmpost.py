"""filmpost.py: the film's photographic finish, applied to rendered frames (numpy).
Halation round highlights, a soft lens bloom, a touch of lateral chromatic aberration, lens softness, a printed-film black
(no digital zero), a gentle vignette and luminance-weighted grain that changes every frame.
usage: python3 filmpost.py IN.png OUT.png [frame_seed]   or   python3 filmpost.py --dir IN_DIR OUT_DIR
"""
import sys, pathlib
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, map_coordinates


def post(a, seed=0, grain=0.006, halation=0.16, black=0.010, vig=0.16):
    h, w, _ = a.shape
    lin = a ** 2.2
    # lateral chromatic aberration: red slightly larger, blue slightly smaller about the centre
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cy, cx = (h - 1) / 2, (w - 1) / 2
    out = np.empty_like(lin)
    for c, k in ((0, 1.0007), (1, 1.0), (2, 0.9993)):
        if k == 1.0: out[..., c] = lin[..., c]; continue
        out[..., c] = map_coordinates(lin[..., c], [cy + (yy - cy) / k, cx + (xx - cx) / k], order=1, mode="nearest")
    lin = out
    # lens softness (CG is too crisp)
    lin = np.stack([gaussian_filter(lin[..., c], 0.55) for c in range(3)], -1)
    # halation: bright cores bleed warm red into the emulsion around them; a broad, faint lens bloom
    lum = lin @ np.array([0.2126, 0.7152, 0.0722])
    hi = np.clip((lum - 0.35) / 0.65, 0, 1) ** 1.5
    s = w * 0.006
    hal = gaussian_filter(hi, s)[..., None] * np.array([1.0, 0.32, 0.12])
    bloom = np.stack([gaussian_filter(lin[..., c] * hi, w * 0.02) for c in range(3)], -1)
    lin = lin + halation * hal + 0.06 * bloom
    # vignette
    r2 = ((xx - cx) / cx) ** 2 * 0.8 + ((yy - cy) / cy) ** 2 * 0.6
    lin = lin * (1 - vig * r2)[..., None]
    d = np.clip(lin, 0, None) ** (1 / 2.2)
    # printed black: shadows sit on a slightly warm floor, never digital zero
    d = black * np.array([1.0, 0.92, 0.85]) + d * (1 - black)
    # grain: strongest in the mids, a little colour, clumped (slightly blurred), new every frame
    g = np.random.default_rng(seed)
    n = g.standard_normal((h, w, 3)).astype(np.float32)
    n = 0.90 * n[..., 1:2] + 0.10 * n
    n = np.stack([gaussian_filter(n[..., c], 0.7) for c in range(3)], -1) * 1.6
    L = d.mean(-1, keepdims=True)
    amp = grain * (0.35 + 2.6 * L * (1 - L))
    d = d + n * amp
    return np.clip(d, 0, 1)


def run(src, dst, seed):
    a = np.asarray(Image.open(src).convert("RGB")).astype(np.float32) / 255
    Image.fromarray((post(a, seed) * 255 + 0.5).astype(np.uint8)).save(dst)


if __name__ == "__main__":
    if sys.argv[1] == "--dir":
        i, o = pathlib.Path(sys.argv[2]), pathlib.Path(sys.argv[3]); o.mkdir(parents=True, exist_ok=True)
        for k, f in enumerate(sorted(i.glob("*.png"))):
            run(f, o / f.name, int("".join(ch for ch in f.stem if ch.isdigit()) or k))
    else:
        run(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 0)
