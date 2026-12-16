"""Shared helpers for the v2 figures (16-dic-2026): style, export (RGB TIFF without alpha, vector PDF, 300-dpi PNG) and
closed-surface cortical maps (lateral + medial, both hemispheres, L/R and A/P marks, colour bar with units)."""
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

COMUN = Path(__file__).resolve().parent.parent / "codigo_original_copia" / "comun"
sys.path.insert(0, str(COMUN))
import analisis as A  # noqa: E402

OUT = Path(__file__).resolve().parent.parent.parent / "figuras"
MM = 1 / 25.4
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"], "font.size": 8,
                     "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
                     "legend.fontsize": 8, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                     "axes.unicode_minus": True, "pdf.fonttype": 42})
# Okabe-Ito
VERM, BLUE, GREY, SKY, ORANGE, GREEN, PURPLE, BLACK = "#D55E00", "#0072B2", "#8C8C8C", "#56B4E9", "#E69F00", "#009E73", "#CC79A7", "#000000"
LOG = {}


def p3(p):
    return "< .001" if p < 0.001 else f"= {p:.3f}".replace("0.", ".", 1)


def letra(fig, s, x, y):
    fig.text(x, y, s, fontsize=10, fontweight="bold", va="top", ha="left")


def guardar(fig, nombre, dpi=600, pdf=True, tight=True):
    kw = dict(bbox_inches="tight", pad_inches=0.02) if tight else {}
    tmp = OUT / f"_{nombre}.png"
    fig.savefig(tmp, dpi=dpi, facecolor="white", **kw)
    im = Image.open(tmp); bg = Image.new("RGB", im.size, "white"); bg.paste(im, mask=im.split()[-1] if im.mode == "RGBA" else None)
    bg.save(OUT / f"{nombre}.tif", compression="tiff_lzw", dpi=(dpi, dpi)); im.close(); tmp.unlink()
    if pdf:
        fig.savefig(OUT / f"{nombre}.pdf", facecolor="white", dpi=600, **kw)
    fig.savefig(OUT / f"{nombre}.png", dpi=300, facecolor="white", **kw)
    Image.open(OUT / f"{nombre}.png").convert("RGB").save(OUT / f"{nombre}.png", dpi=(300, 300))
    plt.close(fig)
    LOG[nombre] = {"width_mm": round(bg.size[0] / dpi * 25.4, 1), "height_mm": round(bg.size[1] / dpi * 25.4, 1), "dpi": dpi}
    return LOG[nombre]


_FS = {}


def _fs():
    if not _FS:
        from nilearn import datasets
        _FS["fs"] = datasets.fetch_surf_fsaverage("fsaverage6")
        import nibabel as nib
        for lado, hemi in (("L", "lh"), ("R", "rh")):
            lab, _, nn = nib.freesurfer.read_annot(A.ATLAS / "freesurfer_icbm152" / "fsaverage_label" / f"{hemi}.aparc.annot")
            _FS[hemi] = (lab[:40962], nn)
    return _FS


def surf_data(values, lado):
    """Vertex data for fsaverage6 (inflated) from 68 DK region values."""
    S = _fs(); hemi = "lh" if lado == "L" else "rh"; lab, nn = S[hemi]
    d = np.full(lab.shape, np.nan)
    for j, nombre in enumerate(nn):
        r = f"{nombre.decode()}_{lado}"
        if r in A.REGIONES:
            d[lab == j] = values[A.REGIONES.index(r)]
    return d


def brain_row(fig, x0, y0, w, h, values, cmap, vmin, vmax, ap=True, vistas=True, hemi_titles=True, cbar=None, lados=("L", "R")):
    """Draw L-lateral, L-medial, R-medial, R-lateral... order: (L lat, L med | R lat, R med). Occupies [x0, x0+w] x [y0, y0+h] in
    figure fractions. cbar=(label, ticks, top_text, bottom_text) draws a colour bar at the right inside this box."""
    from nilearn import plotting
    S = _fs(); fs = S["fs"]
    cb_w = 0.10 * w if cbar else 0.0
    nl = len(lados); bw = (w - cb_w) / (2 * nl)
    k = 0
    for lado, hm in [(l, {"L": "left", "R": "right"}[l]) for l in lados]:
        dato = surf_data(values, lado)
        for vista in ("lateral", "medial"):
            ax = fig.add_axes([x0 + k * bw - 0.14 * bw, y0 + 0.02 * h, 1.28 * bw, 1.0 * h], projection="3d")
            plotting.plot_surf_stat_map(fs[f"infl_{hm}"], dato, hemi=hm, view=vista, bg_map=fs[f"sulc_{hm}"], cmap=cmap, vmin=vmin,
                                        vmax=vmax, symmetric_cbar=False, colorbar=False, axes=ax, figure=fig)
            ax.set_title(""); ax.patch.set_visible(False)
            for coll in ax.collections:
                coll.set_rasterized(True)
            if vistas:
                fig.text(x0 + k * bw + bw / 2, y0 + 0.17 * h, vista.capitalize(), ha="center", va="top", fontsize=8)
            if ap:
                # screen orientation: lh lateral and rh medial look at the left side of the screen = anterior left
                ant_izq = (lado == "L" and vista == "lateral") or (lado == "R" and vista == "medial")
                txt = "A \u2190\u2192 P" if ant_izq else "P \u2190\u2192 A"
                fig.text(x0 + k * bw + bw / 2, y0 + 0.03 * h, txt, ha="center", va="bottom", fontsize=8, color="#333333")
            k += 1
    if hemi_titles:
        for q, l in enumerate(lados):
            fig.text(x0 + (2 * q + 1) * bw, y0 + h, {"L": "Left hemisphere (L)", "R": "Right hemisphere (R)"}[l], ha="center", va="top", fontsize=8, fontweight="bold")
    if cbar:
        label, ticks, top, bot = cbar
        cax = fig.add_axes([x0 + 2 * nl * bw + 0.012 * w, y0 + 0.28 * h, 0.014 * w, 0.46 * h])
        sm = matplotlib.cm.ScalarMappable(norm=matplotlib.colors.Normalize(vmin, vmax), cmap=cmap)
        cb = fig.colorbar(sm, cax=cax); cb.outline.set_linewidth(0.5); cb.set_ticks(ticks)
        cb.ax.tick_params(labelsize=8, width=0.5, length=2)
        cb.set_label(label, fontsize=8)
        if top:
            cax.text(0.5, 1.04, top, transform=cax.transAxes, ha="center", va="bottom", fontsize=8)
        if bot:
            cax.text(0.5, -0.04, bot, transform=cax.transAxes, ha="center", va="top", fontsize=8)


def region_arrays():
    y = A.enigma()["MDD_GROSOR"]
    a = np.load(COMUN / "ahba_dk.npz", allow_pickle=True)
    reg = list(a["regiones"]); genes = list(a["genes"])
    idx = [reg.index(r) for r in A.REGIONES]
    return y, a["expr_media"][idx], genes
