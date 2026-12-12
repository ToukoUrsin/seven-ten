"""titles.py: the title card and the credits, drawn with PIL.
  python3 titles.py title OUT_DIR N_FRAMES WxH FIRST_INDEX        -> f####.png: "7:10" on black, fading in and out
  python3 titles.py credits IN_DIR OUT_DIR FIRST_INDEX             -> the credit cards over the frames of shot 32
  python3 titles.py epigraph OUT_DIR N_FRAMES WxH FIRST_INDEX     -> the opening card: what the daruma's two eyes mean
Fonts: film/fonts (Yuji Syuku, OFL)."""
import sys, pathlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter
HERE = pathlib.Path(__file__).resolve().parent
FONT = str(HERE.parent / "fonts" / "YujiSyuku-Regular.ttf")
CARDS = [
    ["7:10", "Touko Ursin"],
    ["Textures and models: Poly Haven (CC0)", "Typeface: Yuji Syuku (SIL OFL)"],
]


def ramp(i, n, fade):
    return float(np.clip(min(i + 1, n - i) / max(1, fade), 0, 1))


def text_layer(size, lines, px, y_frac):
    W, H = size
    lay = Image.new("L", size, 0); d = ImageDraw.Draw(lay)
    f = ImageFont.truetype(FONT, px)
    lh = int(px * 1.45); y = int(H * y_frac) - lh * len(lines) // 2
    for ln in lines:
        w = d.textlength(ln, font=f); d.text(((W - w) / 2, y), ln, font=f, fill=255); y += lh
    return lay


def title(out, n, res, first):
    W, H = (int(v) for v in res.split("x")); out = pathlib.Path(out); out.mkdir(parents=True, exist_ok=True)
    lay = text_layer((W, H), ["7:10"], int(H * 0.11), 0.47)
    for i in range(n):
        a = ramp(i, n, 18) ** 1.5
        im = Image.new("RGB", (W, H), (3, 3, 3))
        col = Image.new("RGB", (W, H), (236, 226, 208))
        im = Image.composite(col, im, lay.point(lambda v: int(v * a)))
        im.save(out / ("f%04d.png" % (first + i)))


EPIGRAPH_JA = "願いを込めて片目を描き、叶ったらもう片方の目を描く。"
EPIGRAPH_EN = ["A daruma gets one eye when a wish is made,", "and the other when it comes true."]


def epigraph(out, n, res, first):
    W, H = (int(v) for v in res.split("x")); out = pathlib.Path(out); out.mkdir(parents=True, exist_ok=True)
    ja = text_layer((W, H), [EPIGRAPH_JA], int(H * 0.040), 0.43)
    en = text_layer((W, H), EPIGRAPH_EN, int(H * 0.030), 0.58)
    lay = Image.fromarray(np.maximum(np.asarray(ja), np.asarray(en)))
    for i in range(n):
        a = ramp(i, n, 20) ** 1.5
        im = Image.new("RGB", (W, H), (3, 3, 3))
        im = Image.composite(Image.new("RGB", (W, H), (236, 226, 208)), im, lay.point(lambda v: int(v * a)))
        im.save(out / ("f%04d.png" % (first + i)))


def credits(src, out, first):
    fs = sorted(pathlib.Path(src).glob("f*.png")); out = pathlib.Path(out); out.mkdir(parents=True, exist_ok=True)
    n = len(fs); per = n / len(CARDS)
    for i, f in enumerate(fs):
        im = Image.open(f).convert("RGB"); W, H = im.size
        k = min(len(CARDS) - 1, int(i / per)); j = i - int(k * per)
        a = ramp(j, int(per), max(2, int(per * 0.18)))
        lay = text_layer((W, H), CARDS[k], int(H * 0.048), 0.80).point(lambda v: int(v * a))
        yy = np.linspace(0, 1, H)[:, None, None]                    # a soft dark band under the text so it reads on any ground
        band = 1.0 - 0.55 * a * np.clip((yy - 0.62) / 0.12, 0, 1)
        im = Image.fromarray((np.asarray(im, np.float32) * band).clip(0, 255).astype(np.uint8))
        sh = lay.filter(ImageFilter.GaussianBlur(H * 0.008)).point(lambda v: int(min(255, v * 1.2)))
        im = Image.composite(Image.new("RGB", (W, H), (0, 0, 0)), im, sh)
        im = Image.composite(Image.new("RGB", (W, H), (236, 226, 208)), im, lay)
        im.save(out / f.name)  # input frames already carry their film frame numbers


if __name__ == "__main__":
    if sys.argv[1] == "title": title(sys.argv[2], int(sys.argv[3]), sys.argv[4], int(sys.argv[5]))
    elif sys.argv[1] == "epigraph": epigraph(sys.argv[2], int(sys.argv[3]), sys.argv[4], int(sys.argv[5]))
    else: credits(sys.argv[2], sys.argv[3], int(sys.argv[4]))
