"""cut.py: the whole film (or any part of it) as one farm job. cut.json lists the shots in film order: {id, scene, extra, n,
start}; global frame g belongs to the shot with start <= g < start + n and is its local frame g - start + 1 (src: optional
first local frame). Consecutive frames of one shot render in one Blender process (the scene is built once).

  farm-render cut.py --frames 1-6000:2 --out DIR --include ../lib --include ../tex --include ../sim --include . \
      --extra="--cut /ABS/cut.json"
"""
import sys, json, subprocess, pathlib, os, shutil, time
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, __import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "..", "lib"))
import bpy
import k3d
def _ap(p):
    p.add_argument("--cut", required=True)
    p.add_argument("--vmap", default="")  # JSON list: farm frame v renders global frame vmap[v-1], saved as f<v>.png
a = k3d.args(_ap)
vmap = json.loads((HERE / a.vmap).read_text() if not a.vmap.startswith("/") else pathlib.Path(a.vmap).read_text()) if a.vmap else None
items = json.loads(pathlib.Path(a.cut).read_text())
out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
if a.no_render: sys.exit(0)
groups = {}
for v in a.frame_list:
    dst = out / ("f%04d.png" % v)
    g = vmap[v - 1] if vmap else v
    if dst.exists() and dst.stat().st_size > 0: continue
    it = next((i for i in items if i["start"] <= g < i["start"] + i["n"]), None)
    if it is None: continue
    groups.setdefault(it["id"], (it, []))[1].append((v, g - it["start"] + it.get("src", 1)))
for sid, (it, fr) in groups.items():
    tmp = out / ("_tmp_%s" % sid); tmp.mkdir(exist_ok=True)
    t0 = time.time()
    cmd = [bpy.app.binary_path, "-b", "-noaudio", "--factory-startup", "--python-exit-code", "3", "-P", str(HERE / it["scene"]), "--",
           "--frames", ",".join(str(l) for _, l in fr), "--out", str(tmp), "--pct", str(a.pct), "--spp", str(int(round(a.spp * it.get("sppx", 1)))), "--res", "%dx%d" % a.res,
           "--threads", str(a.threads), "--device", a.device or "CPU"] + it.get("extra", "").split()
    r = subprocess.run(cmd, capture_output=True, text=True)
    bad = []
    for g, l in fr:
        src = tmp / ("f%04d.png" % l)
        if src.exists(): os.replace(src, out / ("f%04d.png" % g))
        else: bad.append(g)
    shutil.rmtree(tmp, ignore_errors=True)
    if bad:
        print(r.stdout[-3000:]); print(r.stderr[-3000:])
        print("shot %s: %d frames missing" % (sid, len(bad)), flush=True)
    print("shot %s: %d frames in %.1f s" % (sid, len(fr) - len(bad), time.time() - t0), flush=True)
