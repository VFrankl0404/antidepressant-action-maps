"""Phase 3 (fix of the medial-wall artefact). Renders each 68-region Desikan-Killiany map on the CLOSED fsaverage pial surface
(164k vertices per hemisphere, neuromaps distribution) using the FreeSurfer aparc annotation of fsaverage. The medial wall
('unknown' and 'corpuscallosum') is painted neutral grey, so no lateral region can be seen through a gap, and parcels are
continuous (no seams). Parallel projection is used so that a millimetre scale bar can be drawn; mm-per-pixel is saved.
Run with the brainrender .venv python:  python render_superficie.py [column]
Output: ../salidas/render_fsavg/<column>_<view>.png and escala_mm_por_px.json"""
import os as _os  # repository configuration: DATA_DIR = folder with the downloaded inputs (see README, "Configuration")
DATA_DIR = _os.environ.get("DATA_DIR", _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "../..", "data_external")))
REPO_DIR = _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "../.."))
import csv
import json
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import vedo
from matplotlib import colormaps

vedo.settings.default_backend = "vtk"
AQUI = Path(__file__).resolve().parent
CSV = AQUI.parent / "salidas" / "extra01_mapas_68_regiones.csv"
OUT = AQUI.parent / "salidas" / "render_fsavg"; OUT.mkdir(parents=True, exist_ok=True)
BR = Path(_os.path.join(DATA_DIR, "atlas"))
SURF = BR / "_neuromaps" / "atlases" / "fsaverage" / "tpl-fsaverage_den-164k_hemi-{H}_pial.surf.gii"
ANNOT = BR / "freesurfer_icbm152" / "fsaverage_label" / "{h}.aparc.annot"
GRIS = np.array([0.72, 0.72, 0.72])
SIZE = (1300, 1000)
VISTAS = {"L_lateral": ("L", (-1, 0, 0), (0, 0, 1)), "L_medial": ("L", (1, 0, 0), (0, 0, 1)),
          "R_medial": ("R", (-1, 0, 0), (0, 0, 1)), "R_lateral": ("R", (1, 0, 0), (0, 0, 1)),
          "dorsal": ("LR", (0, 0, 1), (0, 1, 0)), "ventral": ("LR", (0, 0, -1), (0, 1, 0))}


def superficies():
    out = {}
    for H, h in (("L", "lh"), ("R", "rh")):
        g = nib.load(str(SURF).format(H=H))
        v, f = g.darrays[0].data.astype(np.float64), g.darrays[1].data
        lab, _, names = nib.freesurfer.read_annot(str(ANNOT).format(h=h))
        names = [n.decode() for n in names]
        reg = np.array([names[k] if k >= 0 else "unknown" for k in lab], dtype=object)
        out[H] = (v, f, reg)
    return out


def colores(reg, valores, H, vmax, cmap):
    rgb = np.tile(GRIS, (len(reg), 1))
    cm = colormaps[cmap]
    for r in np.unique(reg):
        if r in ("unknown", "corpuscallosum"):
            continue
        val = valores.get(f"{r}_{H}", np.nan)
        if np.isfinite(val):
            rgb[reg == r] = cm((np.clip(val / vmax, -1, 1) + 1) / 2)[:3]
    return (np.hstack([rgb, np.ones((len(reg), 1))]) * 255).astype(np.uint8)


def render(sup, valores, prefijo, vmax, cmap="RdBu_r"):
    mallas = {}
    for H, (v, f, reg) in sup.items():
        m = vedo.Mesh([v, f]).lighting("default")
        m.compute_normals()
        m.pointcolors = colores(reg, valores, H, vmax, cmap)
        mallas[H] = m
    escala = {}
    for nombre, (hs, pos, up) in VISTAS.items():
        act = [mallas[H] for H in hs]
        plt = vedo.Plotter(offscreen=True, size=SIZE, bg="white")
        plt.add(*act)
        b = np.array([m.bounds() for m in act]); lo, hi = b[:, ::2].min(0), b[:, 1::2].max(0)
        cen = (lo + hi) / 2; ext = hi - lo
        cam = plt.renderer.GetActiveCamera()
        cam.ParallelProjectionOn()
        cam.SetFocalPoint(*cen); cam.SetPosition(*(cen + 500 * np.array(pos, float))); cam.SetViewUp(*up)
        upv = np.array(up, float); horiz = np.cross(upv, np.array(pos, float))
        hmm = float(np.abs(horiz) @ ext); vmm = float(np.abs(upv) @ ext)
        ps = 0.53 * max(vmm, hmm * SIZE[1] / SIZE[0])
        cam.SetParallelScale(ps)
        plt.renderer.ResetCameraClippingRange()
        plt.show(interactive=False, resetcam=False)
        plt.screenshot(f"{prefijo}_{nombre}.png", scale=1)
        plt.close()
        escala[nombre] = 2 * ps / SIZE[1]  # mm per pixel
    return escala


def main(solo=None):
    filas = list(csv.DictReader(open(CSV, encoding="utf-8-sig")))
    cols = [c for c in filas[0] if c != "region"]
    if solo:
        cols = [solo]
    sup = superficies()
    escala = {}
    for c in cols:
        valores = {f["region"]: float(f[c]) for f in filas}
        vmax = 0.15 if c.startswith("ENIGMA") else 2.5
        escala = render(sup, valores, str(OUT / c), vmax)
        print("ok", c, flush=True)
    json.dump(escala, open(OUT / "escala_mm_por_px.json", "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
