"""Offscreen 3D rendering of 68-region Desikan-Killiany maps on the MNI meshes of the project atlas (brainrender/mallas_mni/
corteza_dk, the same meshes shown by the web viewers), with vedo/VTK. Run with the brainrender .venv python.
Usage: python render3d.py <csv with region column> <column> <out_png_prefix> [vmax] [cmap]
Writes one PNG per view (lateral/medial for each hemisphere, plus dorsal and ventral of the whole brain)."""
import os as _os  # repository configuration: DATA_DIR = folder with the downloaded inputs (see README, "Configuration")
DATA_DIR = _os.environ.get("DATA_DIR", _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "data_external")))
REPO_DIR = _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), ".."))
import csv
import sys
from pathlib import Path

import numpy as np
import vedo
from matplotlib import colormaps

vedo.settings.default_backend = "vtk"
MALLAS = Path(_os.path.join(DATA_DIR, "mallas_mni/corteza_dk"))
VISTAS = {  # camera position relative to the focal point, view-up
    "L_lateral": ((-1, 0, 0), (0, 0, 1)), "L_medial": ((1, 0, 0), (0, 0, 1)),
    "R_lateral": ((1, 0, 0), (0, 0, 1)), "R_medial": ((-1, 0, 0), (0, 0, 1)),
    "dorsal": ((0, 0, 1), (0, 1, 0)), "ventral": ((0, 0, -1), (0, 1, 0)),
}


def leer(csvf, col):
    out = {}
    for f in csv.DictReader(open(csvf, encoding="utf-8-sig")):
        out[f["region"]] = float(f[col])
    return out


def color(v, vmax, cmap):
    if not np.isfinite(v):
        return (0.8, 0.8, 0.8)
    c = colormaps[cmap]((np.clip(v / vmax, -1, 1) + 1) / 2)
    return tuple(float(x) for x in c[:3])


def render(valores, prefijo, vmax=None, cmap="RdBu_r", size=(1400, 1100), vistas=None):
    vmax = vmax or float(np.nanmax(np.abs(list(valores.values()))))
    mallas = {}
    for reg, v in valores.items():
        f = MALLAS / f"dk_{reg}.obj"
        if f.exists():
            m = vedo.Mesh(str(f)).c(color(v, vmax, cmap)).lighting("default")
            m.compute_normals()
            mallas[reg] = m
    salidas = []
    for nombre, (pos, up) in (vistas or VISTAS).items():
        if nombre.startswith("L_"):
            act = [m for r, m in mallas.items() if r.endswith("_L")]
        elif nombre.startswith("R_"):
            act = [m for r, m in mallas.items() if r.endswith("_R")]
        else:
            act = list(mallas.values())
        plt = vedo.Plotter(offscreen=True, size=size, bg="white")
        plt.add(*act)
        cen = np.mean([m.center_of_mass() for m in act], axis=0)
        cam = plt.renderer.GetActiveCamera()
        cam.SetFocalPoint(*cen)
        cam.SetPosition(*(cen + 400 * np.array(pos, float)))
        cam.SetViewUp(*up)
        plt.renderer.ResetCamera()
        cam.Zoom(1.35)
        plt.show(interactive=False, resetcam=False)
        ruta = f"{prefijo}_{nombre}.png"
        plt.screenshot(ruta, scale=1)
        plt.close()
        salidas.append(ruta)
    return salidas


if __name__ == "__main__":
    csvf, col, pref = sys.argv[1:4]
    vmax = float(sys.argv[4]) if len(sys.argv) > 4 else None
    cmap = sys.argv[5] if len(sys.argv) > 5 else "RdBu_r"
    print(render(leer(csvf, col), pref, vmax, cmap))
