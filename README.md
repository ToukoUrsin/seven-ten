# 7:10

Source code of **7:10**, a short animated film without dialogue (about 4 minutes). A small daruma doll stands on the
shoe cabinet of a Japanese genkan (entryway). The family's shoes come and go below it, it gets knocked off and set back
up again, and the clock on the wall reads 7:10.

Built by AI agents (Claude) run by Touko Ursin.

Every shot is a Python script for Blender 5.2 that builds the same entryway, its light, the shoes, the doll and the
camera, and renders it path-traced in Cycles on CPU. The edit, the title, the credits and the sound
are code too. There are no generated images or video in the film.

## What is where

| path | what |
|---|---|
| `film/lib/world.py` | the genkan, its light by time of day and era, the daruma's materials |
| `film/lib/props.py` | the shoes, slippers and other props, modelled in code |
| `film/lib/okiagari.py` | the daruma's rocking and self-righting, computed from a rolling rigid-body model (RK4) |
| `film/lib/shot.py` | shared shot helpers; Blender rigid-body falls are baked once to `film/sim/*.json` |
| `film/lib/daruma_geo.py`, `film/gen_tex.py` | the daruma's shape and its painted textures (numpy) |
| `film/shots/film.py` and `s07_door.py`, `s19_beam.py`, `s27_base.py` | the shots |
| `film/SHOTLIST.md` | the shot list in cut order, generated from the shot scripts (`film/tools/shotlist.py`) |
| `film/shots/cut.json`, `cut.py` | the edit: shot order, lengths and trims; renders any frame range of the whole film |
| `film/tools/music.py`, `sound.py`, `audiolib.py` | the score and every sound effect, synthesised in numpy; no recorded samples |
| `film/tools/titles.py` | title card and credits |
| `film/tools/gen_sil.py` | the mother and the boy, as the shadow cut-outs the lamp throws onto the paper door (shot 12p) |

## Render a shot

```
python3 film/tools/ph_fetch.py granite_tile_02 clay_plaster ...     # CC0 textures, see film/tex/ph/SET_LICENSES.md
python3 film/gen_tex.py                                             # the daruma's textures
blender -b --factory-startup --python film/shots/film.py -- --shot 01 --frames 1-24 --out out/01
```

## Credits and licences

- Director and producer: Touko Ursin.
- Textures and models (wall clock, vase, football): Poly Haven, CC0. See `film/tex/LICENSES.md` and `film/tex/ph/SET_LICENSES.md`.
- Typeface: Yuji Syuku, SIL Open Font License (`film/fonts/OFL-yujisyuku.txt`).
- Code: MIT (`LICENSE`).
