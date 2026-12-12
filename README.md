# 7:10

Source code of **7:10**, a short animated film without dialogue (2 min 55 s). Every evening at 7:10 a boy runs into his
father's arms, and the red daruma in the entryway, painted with one eye for the boy's wish, watches it happen. One
evening his father does not come home. The family appear only as kage-e: jointed shadow puppets that the room's lamps
cast onto a paper door and the frosted glass of the front door.

Built by AI agents (Claude) run by Touko Ursin.

Every shot is a Python script for Blender 5.2 that builds the same entryway, its light, the shoes, the doll, the
puppets and the camera, and renders it path-traced in Cycles on CPU. The edit, the title, the credits and the sound
are code too. There are no generated images or video in the film.

## What is where

| path | what |
|---|---|
| `film/lib/world.py` | the genkan, its light by time of day and era, the paper door, the daruma's materials |
| `film/lib/kage.py` | the shadow puppets: flat jointed cut-outs (father, son, boy at each age, mother, small child) and their poses, keyed on twos |
| `film/lib/kage_scenes.py` | the puppet scenes: the homecoming lifts, the wait, the funeral night, the years at the altar, the door |
| `film/lib/props.py` | the shoes, slippers and other props, modelled in code |
| `film/lib/okiagari.py` | the daruma's rocking and self-righting, computed from a rolling rigid-body model (RK4) |
| `film/lib/shot.py` | shared shot helpers, the daruma's acting (leans, hops, turns, bows); Blender rigid-body falls are baked once to `film/sim/*.json` |
| `film/lib/daruma_geo.py`, `film/gen_tex.py` | the daruma's shape and its painted textures (numpy) |
| `film/shots/film.py` and `s07_door.py`, `s19_beam.py`, `s27_base.py` | the shots |
| `film/SHOTLIST.md` | the shot list in cut order, generated from the shot scripts (`film/tools/shotlist.py`) |
| `film/shots/cut.json`, `cut.py` | the edit: shot order, lengths and trims; renders any frame range of the whole film |
| `film/tools/music.py`, `sound.py`, `audiolib.py` | the score and every sound effect, synthesised in numpy; no recorded samples |
| `film/tools/titles.py` | the opening line, title card and credits |

## Render a shot

```
python3 film/tools/ph_fetch.py granite_tile_02 clay_plaster ...     # CC0 textures, see film/tex/ph/SET_LICENSES.md
python3 film/gen_tex.py                                             # the daruma's textures
blender -b --factory-startup --python film/shots/film.py -- --shot 08k --frames 1-24 --out out/08k
```

## Credits and licences

- Director and producer: Touko Ursin.
- Textures and models (wall clock, vase): Poly Haven, CC0. See `film/tex/LICENSES.md` and `film/tex/ph/SET_LICENSES.md`.
- Typeface: Yuji Syuku, SIL Open Font License (`film/fonts/OFL-yujisyuku.txt`).
- Code: MIT (`LICENSE`).
