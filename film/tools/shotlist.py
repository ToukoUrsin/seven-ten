"""shotlist.py: writes SHOTLIST.md, the film's shot list in cut order, from cut.json and each shot's own description
(the docstrings in shots/*.py). python3 tools/shotlist.py > SHOTLIST.md"""
import ast, json, pathlib, re
FILM = pathlib.Path(__file__).resolve().parents[1]
SH = FILM / "shots"
FPS = 24
cut = json.loads((SH / "cut_full.json").read_text())
doc = {}
tree = ast.parse((SH / "film.py").read_text())
for fn in tree.body:
    if isinstance(fn, ast.FunctionDef):
        for d in fn.decorator_list:
            if isinstance(d, ast.Call) and getattr(d.func, "id", "") == "shot":
                doc[d.args[0].value] = " ".join((ast.get_docstring(fn) or "").split())
def module_doc(name):
    t = ast.get_docstring(ast.parse((SH / name).read_text())) or ""
    t = t.split("\n\n")[0]
    return " ".join(re.sub(r"^\S+\.py: shot \d+ of \"7:10\"\. ", "", t).split())
OTHER = {
    "07": module_doc("s07_door.py"),
    "19": module_doc("s19_beam.py"),
    "20": "Aftershock: in the flashlight beam the daruma, pinned on its side, rocks itself free and rises.",
    "07e": "The evening nobody comes: 7:10, the frosted glass of the front door stays empty; the daruma turns to the door and leans toward it.",
    "24": "Years later, 7:10: the shadow on the frosted glass again and the daruma turns to the door; the door slides open; this time it is the son coming home.",
    "24c": doc.get("06", "") + " (years later)",
    "27": module_doc("s27_base.py"),
}
def tc(f): s = (f - 1) / FPS; return "%d:%04.1f" % (s // 60, s % 60)
print("# 7:10: shot list\n")
print("Written with the film by the AI agents (Claude) that built it; generated from cut.json and the shot scripts by tools/shotlist.py.\n")
print("| # | shot | at | length | what happens |\n|---|---|---|---|---|")
print("| 0 | epigraph | 0:00.0 | %.1f s | Black card: 願いを込めて片目を描き、叶ったらもう片方の目を描く。 / A daruma gets one eye when a wish is made, and the other when it comes true. |" % ((cut[0]["start"] - 1) / FPS))
for k, c in enumerate(cut, 1):
    sid = c["id"]
    text = OTHER.get(sid) or doc.get(sid) or doc.get(c["extra"].split("--shot ")[-1].split()[0], "")
    if sid == "32": text = "Title card (5 s), then: " + text
    print("| %d | %s | %s | %.1f s | %s |" % (k, sid, tc(c["start"]), c["n"] / FPS, text.replace("|", "/")))
