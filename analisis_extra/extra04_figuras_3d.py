"""Composes the 3D renders (extra02) into Figure 2 and Supplementary Figures 1-2 (180 mm wide, Arial 5-7 pt, TIFF 600 dpi + PDF)."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import colormaps  # noqa: E402
from matplotlib.colors import Normalize  # noqa: E402
from PIL import Image  # noqa: E402

AQUI = Path(__file__).parent
REN = AQUI / "salidas" / "render"
FIG = AQUI.parent / "figuras"
MM = 1 / 25.4
plt.rcParams.update({"font.family": "Arial", "font.size": 6, "pdf.fonttype": 42})
NOMV = {"L_lateral": "Left lateral", "L_medial": "Left medial", "R_medial": "Right medial", "R_lateral": "Right lateral",
        "dorsal": "Dorsal", "ventral": "Ventral"}
TARGET_LABEL = {"alpha1A": "α1A (ADRA1A)", "alpha2A": "α2A (ADRA2A)", "sigma1": "σ1 (SIGMAR1)", "5-HT2C": "5-HT2C (HTR2C)",
                "5-HT3": "5-HT3 (HTR3A)", "5-HT7": "5-HT7 (HTR7)", "H1": "H1 (HRH1)", "M3": "M3 (CHRM3)"}


def recorte(ruta, margen=6):
    im = Image.open(ruta).convert("RGB")
    a = np.asarray(im)
    mask = (a < 245).any(axis=2)
    ys, xs = np.where(mask)
    return a[max(ys.min() - margen, 0):ys.max() + margen, max(xs.min() - margen, 0):xs.max() + margen]


def rejilla(filas, vistas, salida, titulo_col=True, ancho=180, alto_celda=24, barras=(("Predicted action (z)", 2.5),)):
    nr, nc = len(filas), len(vistas)
    H = alto_celda * nr + 22
    fig = plt.figure(figsize=(ancho * MM, H * MM))
    left, right, top, bottom = 0.13, 0.99, 1 - 6 / H, 16 / H
    w = (right - left) / nc; h = (top - bottom) / nr
    for i, (col, etiqueta) in enumerate(filas):
        for j, v in enumerate(vistas):
            ax = fig.add_axes([left + j * w, top - (i + 1) * h, w * 0.98, h * 0.96])
            ax.imshow(recorte(REN / f"{col}_{v}.png")); ax.set_aspect("equal"); ax.axis("off")
            if i == 0 and titulo_col:
                ax.set_title(NOMV[v], fontsize=6)
        fig.text(left - 0.01, top - (i + 0.5) * h, etiqueta, ha="right", va="center", fontsize=6.5, fontweight="bold")
    for k, (lab, vmax) in enumerate(barras):
        cax = fig.add_axes([0.25 + k * 0.4, 10 / H, 0.3, 2 / H])
        cb = fig.colorbar(plt.cm.ScalarMappable(Normalize(-vmax, vmax), colormaps["RdBu_r"]), cax=cax, orientation="horizontal")
        cb.set_label(lab, fontsize=6); cb.ax.tick_params(labelsize=5.5, width=0.4, length=2); cb.outline.set_linewidth(0.4)
    fig.savefig(FIG / f"{salida}.tif", dpi=600, pil_kwargs={"compression": "tiff_lzw"})
    fig.savefig(FIG / f"{salida}.pdf"); fig.savefig(FIG / f"{salida}.png", dpi=300)
    plt.close(fig)


def main():
    v4 = ["L_lateral", "L_medial", "R_medial", "R_lateral"]
    filas = [(f"drug_{d}", d) for d in ("Bupropion", "Mirtazapine", "Psilocin", "Amitriptyline", "Escitalopram", "Ketamine")]
    filas.append(("ENIGMA_MDD_adult_d", "Adult MDD\n(Cohen's d)"))
    rejilla(filas, v4, "Figure2", alto_celda=25, barras=(("Predicted action (z), rows 1–6", 2.5), ("Cohen's d, adult MDD", 0.15)))
    v6 = ["L_lateral", "L_medial", "R_medial", "R_lateral", "dorsal", "ventral"]
    drogas = ["Fluoxetine", "Sertraline", "Paroxetine", "Citalopram", "Escitalopram", "Venlafaxine", "Duloxetine",
              "Amitriptyline", "Nortriptyline", "Clomipramine", "Mirtazapine", "Bupropion", "Ketamine", "Psilocin"]
    for k in range(2):
        rejilla([(f"drug_{d}", d) for d in drogas[7 * k:7 * k + 7]], v6, f"SupplementaryFigure1_part{k + 1}", alto_celda=22)
    import csv
    cols = next(csv.reader(open(AQUI / "salidas" / "extra01_mapas_68_regiones.csv", encoding="utf-8-sig")))
    tg = [c for c in cols if c.startswith("target_") and c[7:] not in ("CB1", "GABAA", "KOR", "MOR", "a4b2")]  # 21 modelled targets
    assert len(tg) == 21
    for k in range(3):
        sel = tg[7 * k:7 * k + 7]
        rejilla([(c, TARGET_LABEL.get(c[7:], c[7:])) for c in sel], v6, f"SupplementaryFigure2_part{k + 1}", alto_celda=22,
                barras=(("Target density (z)", 2.5),))


if __name__ == "__main__":
    main()
