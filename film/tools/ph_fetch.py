"""fetch CC0 Poly Haven texture maps (diffuse, normal GL, roughness) into film/tex/ph/<id>/ and log the licence."""
import json, sys, urllib.request, pathlib
OUT = pathlib.Path(__file__).resolve().parents[1] / "tex" / "ph"
def get(u):
    return urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "film-asset-fetch"})).read()
lic = OUT / "SET_LICENSES.md"
for spec in sys.argv[1:]:
    aid, res = (spec.split(":") + ["2k"])[:2]
    files = json.loads(get("https://api.polyhaven.com/files/" + aid))
    d = OUT / aid; d.mkdir(parents=True, exist_ok=True)
    for key, short in (("Diffuse", "diff"), ("nor_gl", "nor"), ("Rough", "rough")):
        if key not in files: print(aid, "no", key); continue
        u = files[key][res]["jpg"]["url"]
        (d / (short + ".jpg")).write_bytes(get(u))
    with open(lic, "a") as f:
        f.write(f"- {aid} ({res}): https://polyhaven.com/a/{aid} CC0 1.0 (Poly Haven)\n")
    print("ok", aid)
