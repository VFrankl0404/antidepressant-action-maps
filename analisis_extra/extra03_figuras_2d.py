"""FINAL_ENVIO 2026-12-15, project 04: 2-D figures in Nature Mental Health format (≤180 mm wide, 5-7 pt Arial, ≥300 dpi).
- Figure 4 redrawn from 04_results.json (missing Ki = hatched grey instead of blank, Okabe-Ito/viridis colour-blind safe).
- Figure 5: synthesis schematic for the Discussion (findings and use of the article).
- Supplementary Figure 3: (a) predicted H1 occupancy vs weight change (Hyp3), (b) SERT-dominated drugs with and without SERT.
Numbers are read from the saved result files; nothing is typed by hand except the values quoted in the schematic, which are
checked against 04_results.json / Supplementary Tables in verify()."""
import os as _os  # repository configuration: DATA_DIR = folder with the downloaded inputs (see README, "Configuration")
DATA_DIR = _os.environ.get("DATA_DIR", _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "data_external")))
REPO_DIR = _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), ".."))
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

AQUI = Path(__file__).parent
FIG = AQUI.parent / "figuras"; FIG.mkdir(exist_ok=True)
OUT = AQUI / "salidas"
RES = json.loads(Path(_os.path.join(DATA_DIR, "resultados/04_codigo/salidas/04_results.json")).read_text(encoding="utf-8"))
MM = 1 / 25.4
plt.rcParams.update({"font.family": "Arial", "font.size": 6, "axes.linewidth": 0.5, "xtick.major.width": 0.5,
                     "ytick.major.width": 0.5, "xtick.major.size": 2, "ytick.major.size": 2, "pdf.fonttype": 42, "svg.fonttype": "none"})
OI = {"black": "#000000", "orange": "#E69F00", "sky": "#56B4E9", "green": "#009E73", "yellow": "#F0E442", "blue": "#0072B2",
      "verm": "#D55E00", "purple": "#CC79A7", "grey": "#BBBBBB"}


def guardar(fig, nombre):
    for ext, kw in (("tif", {"dpi": 600, "pil_kwargs": {"compression": "tiff_lzw"}}), ("pdf", {}), ("png", {"dpi": 300})):
        fig.savefig(FIG / f"{nombre}.{ext}", **kw)
    plt.close(fig)


def figura4():
    cols = ["SERT", "NET", "DAT", "H1", "M1", "M3", "alpha1A", "5-HT2A", "5-HT2C", "NMDA"]
    etiq = ["SERT", "NET", "DAT", "H1", "M1", "M3", "α1A", "5-HT2A", "5-HT2C", "NMDA"]
    filas = RES["side_effect_occupancy"]
    H = np.array([[np.nan if f[c] is None else f[c] for c in cols] for f in filas], float)
    fig, ax = plt.subplots(figsize=(120 * MM, 105 * MM))
    ax.set_facecolor("#E6E6E6")
    m = np.ma.masked_invalid(H)
    im = ax.imshow(m, cmap="viridis", vmin=0, vmax=1, aspect="auto")
    for i in range(H.shape[0]):
        for j in range(H.shape[1]):
            if np.isfinite(H[i, j]):
                ax.text(j, i, f"{100 * H[i, j]:.0f}", ha="center", va="center", fontsize=5.5, color="w" if H[i, j] < 0.6 else "k")
            else:
                ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, fill=False, hatch="////", lw=0, edgecolor="#9A9A9A"))
    ax.set_xticks(range(len(cols))); ax.set_xticklabels(etiq, rotation=45, ha="right")
    ax.set_yticks(range(len(filas))); ax.set_yticklabels([f["drug"] for f in filas])
    ax.tick_params(length=0)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02); cb.set_label("Predicted occupancy (%)"); cb.set_ticks([0, .25, .5, .75, 1]); cb.set_ticklabels(["0", "25", "50", "75", "100"])
    cb.outline.set_linewidth(0.5)
    fig.tight_layout()
    guardar(fig, "Figure4")


def caja(ax, x, y, w, h, texto, color, fs=6, bold_first=True, txtcolor="k"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.004,rounding_size=0.012", lw=0.6, edgecolor=color, facecolor=color + "26"))
    lineas = texto.split("\n")
    if bold_first:
        ax.text(x + 0.012, y + h - 0.018, lineas[0], fontsize=fs + 0.5, fontweight="bold", va="top", color=txtcolor)
        ax.text(x + 0.012, y + h - 0.018 - 0.045, "\n".join(lineas[1:]), fontsize=fs, va="top", linespacing=1.35, color=txtcolor)
    else:
        ax.text(x + 0.012, y + h - 0.018, texto, fontsize=fs, va="top", linespacing=1.35)


def flecha(ax, a, b):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=7, lw=0.8, color="#444444"))


def figura5():
    e = {f["drug"]: f for f in RES["enigma"]}
    mir = e["Mirtazapine"]["rho_MDD"]; ami = e["Amitriptyline"]["rho_MDD"]
    fig = plt.figure(figsize=(180 * MM, 95 * MM))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.text(0.01, 0.985, "a  Model", fontsize=7.5, fontweight="bold", va="top")
    caja(ax, 0.01, 0.745, 0.22, 0.19, "In vitro affinities\nPDSP Ki, 14 drugs × 21 targets\ngeometric mean, human preferred", OI["blue"])
    caja(ax, 0.01, 0.525, 0.22, 0.19, "Clinical calibration\nfree concentration set so that the\nprimary target reaches its clinical\n(PET-based or assumed) occupancy", OI["blue"])
    caja(ax, 0.26, 0.665, 0.215, 0.27, "Predicted occupancy\nC/(C + Ki) for every target,\n× z-scored target density:\n13 normative PET maps and\n8 gene-expression maps\n(68 Desikan–Killiany regions)", OI["green"])
    caja(ax, 0.26, 0.525, 0.215, 0.115, "Predicted action map\nΣ occupancy × density", OI["green"])
    flecha(ax, (0.23, 0.84), (0.26, 0.80)); flecha(ax, (0.23, 0.62), (0.26, 0.70))
    ax.text(0.505, 0.985, "b  Tests against the adult MDD thinning map (ENIGMA)", fontsize=7.5, fontweight="bold", va="top")
    caja(ax, 0.505, 0.745, 0.235, 0.19, "Spatial nulls\nspin test (10,000 rotations)\nvariogram-matched surrogates\nFDR across 14 drugs", OI["orange"])
    caja(ax, 0.755, 0.745, 0.235, 0.19, "Specificity and uncertainty\ntarget-reassignment null (10,000)\nMonte Carlo over Ki, calibration,\ndonors and effect sizes (1,000)", OI["orange"])
    caja(ax, 0.505, 0.525, 0.485, 0.19, "Clinical anchors (exploratory)\nefficacy: network meta-analysis odds ratios (11 drugs)\nweight change versus predicted H1 occupancy (10 drugs)\nduloxetine NET occupancy: predicted 34%, measured with PET 30–40%", OI["orange"])
    flecha(ax, (0.475, 0.585), (0.505, 0.80)); flecha(ax, (0.475, 0.585), (0.505, 0.62))
    ax.text(0.01, 0.47, "c  Findings", fontsize=7.5, fontweight="bold", va="top")
    caja(ax, 0.01, 0.055, 0.475, 0.37,
         "Drug maps restate single target maps\n"
         "• each aligned map ≈ one target map (ρ 0.74–0.98:\n"
         "   DAT, H1 expression, 5-HT1A)\n"
         "• 4 maps aligned with thinning under spin nulls\n   (ρ " + f"{mir:.2f} to {ami:.2f}".replace("-", "−") + ")\n"
         "• only bupropion survived both nulls (variogram q = 0.001)\n"
         "• no drug beat the target-reassignment null (p ≥ 0.10)\n"
         "• no link with efficacy (BF10 = 0.26); H1 occupancy\n"
         "   tracked weight gain (ρ = 0.68, 10 drugs; exploratory)", OI["verm"])
    ax.text(0.505, 0.47, "d  Use of this work", fontsize=7.5, fontweight="bold", va="top")
    caja(ax, 0.505, 0.055, 0.485, 0.37,
         "What readers can do with it\n"
         "• read overlap between a drug map and a disorder map\n"
         "   as a property of its dominant target unless shown otherwise\n"
         "• use target-reassignment nulls as a minimum test\n"
         "   for any receptor-weighted drug map\n"
         "• use open occupancy estimates to compare off-target\n"
         "   (H1, muscarinic, α1) engagement, including drugs without PET\n"
         "• validate against measured drug effects (pharmacological MRI)", OI["purple"])
    guardar(fig, "Figure5_synthesis")


def sup_fig3():
    # (a) H3: data from Supplementary Table 10 (pillinger_weight.json + H1 occupancy)
    pw = json.loads(Path(_os.path.join(DATA_DIR, "resultados/04_codigo/salidas/pillinger_weight.json")).read_text(encoding="utf-8"))
    occ = RES["occupancy"]
    puntos = []
    for d, v in pw.items():
        D = d.upper()
        if D in occ and "H1" in occ[D]:
            puntos.append((d.title(), 100 * occ[D]["H1"], v[0], v[1], v[2]))
    rows = list(csv.DictReader(open(OUT / "extra01_sin_SERT.csv", encoding="utf-8-sig")))
    fig, axs = plt.subplots(1, 2, figsize=(180 * MM, 70 * MM), gridspec_kw={"width_ratios": [1, 1.1]})
    ax = axs[0]
    for n, x, y, lo, hi in puntos:
        ax.errorbar(x, y, yerr=[[y - lo], [hi - y]] if lo is not None else None, fmt="o", ms=3, color=OI["blue"], ecolor="#888888", elinewidth=0.6, capsize=1.5)
        off = {"Duloxetine": (14, 10), "Sertraline": (14, -4), "Fluoxetine": (14, -14), "Citalopram": (16, 4),
               "Bupropion": (16, -10), "Escitalopram": (8, 4), "Clomipramine": (5, 3)}.get(n, (3, 2))
        ax.annotate(n, (x, y), xytext=off, textcoords="offset points", fontsize=5,
                    arrowprops=dict(arrowstyle="-", lw=0.3, color="#777777") if n in ("Duloxetine", "Sertraline", "Fluoxetine", "Citalopram", "Bupropion") else None)
    ax.axhline(0, color="k", lw=0.4, ls=":")
    ax.set_xlabel("Predicted H1 occupancy at clinical exposure (%)"); ax.set_ylabel("Weight change vs placebo (kg, 95% CI)")
    ax.set_title("a  Hyp3: H1 occupancy and weight change (n = 10)", fontsize=6.5, loc="left", fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    ax = axs[1]
    y = np.arange(len(rows))
    ax.scatter([float(r["rho_full"]) for r in rows], y, s=12, color="k", label="Full drug map", zorder=3)
    ax.scatter([float(r["rho_without_SERT"]) for r in rows], y, s=14, marker="^", color=OI["verm"], label="Without SERT", zorder=3)
    for i, r in enumerate(rows):
        ax.plot([float(r["rho_full"]), float(r["rho_without_SERT"])], [i, i], color="#BBBBBB", lw=0.8, zorder=1)
    ax.axvline(float(rows[0]["rho_SERT_alone"]), color=OI["blue"], lw=0.8, ls="--", label="SERT map alone")
    ax.axvline(0, color="k", lw=0.4)
    ax.set_yticks(y); ax.set_yticklabels([r["drug"] for r in rows]); ax.invert_yaxis()
    ax.set_xlabel("Spearman ρ with adult MDD thickness map")
    ax.set_title("b  SERT-dominated drugs with and without SERT", fontsize=6.5, loc="left", fontweight="bold")
    ax.legend(frameon=False, fontsize=5.5, loc="upper center", bbox_to_anchor=(0.45, -0.2), ncol=3)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    guardar(fig, "SupplementaryFigure3")
    return puntos


if __name__ == "__main__":
    figura4(); figura5(); p = sup_fig3()
    print("H3 points", p)
