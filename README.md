# Florence wall art

A 3D-printed relief of Florence around 1490, seen from above. It is a 2.5 × 1 m band along the Arno at 1:1000, printed in tiles on a Bambu Lab P2S with an AMS.

All design decisions (D1 to D11) are in the design doc: https://claude.ai/artifact/R4sj8Aozt59KSHQWsRR37u

## How it works

1. **Data.** OpenStreetMap for buildings, streets, the river and gardens, plus manual historical fixes in `overrides/` (D7).
2. **Settings.** Everything visual lives in `config/project.toml` and `config/landmarks.toml`. Change a number and regenerate (D3, D7).
3. **Tiles.** `build_test_tile.py` builds one tile with one object per colour role (ground, river, green, buildings). Landmarks are separate insert files (D8). Tile edges run along streets, not through buildings (D11).
4. **Look.** `out/*/preview.png` is a quick grazing-light preview. For real renders, open Blender and run `blender/setup_scene.py`.

## Run

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
python build_test_tile.py data/raw/florence_band.osm
```

Get the OSM data for the band from
`https://overpass-api.de/api/map?bbox=11.2380,43.7640,11.2710,43.7745`
and save it as `data/raw/florence_band.osm`.

## Manual edits

Anything in `overrides/` and `config/` is yours. The pipeline only reads these, and never writes to them.
