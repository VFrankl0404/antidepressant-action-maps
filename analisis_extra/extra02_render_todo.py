"""Renders every 68-region map exported by extra01 (14 drug maps, 21 target maps, adult MDD map) in six views with the
project's MNI Desikan-Killiany meshes. Run with the brainrender .venv python. Output: salidas/render/<column>_<view>.png"""
import csv
import sys
from pathlib import Path

AQUI = Path(__file__).parent
sys.path.insert(0, str(AQUI))
import render3d as R  # noqa: E402

CSV = AQUI / "salidas" / "extra01_mapas_68_regiones.csv"
OUT = AQUI / "salidas" / "render"; OUT.mkdir(parents=True, exist_ok=True)

cols = next(csv.reader(open(CSV, encoding="utf-8-sig")))[1:]
for c in cols:
    if (OUT / f"{c}_ventral.png").exists():
        continue
    vmax, cmap = (0.15, "RdBu_r") if c.startswith("ENIGMA") else (2.5, "RdBu_r")
    R.render(R.leer(CSV, c), str(OUT / c), vmax, cmap, size=(1300, 1000))
    print("ok", c, flush=True)
