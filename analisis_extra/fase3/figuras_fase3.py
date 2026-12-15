"""Phase 3 figures for manuscript 04 (Nature Mental Health). All text >= 8 pt at final size, 165 mm wide (fits the text block
of the manuscript at 1:1 and the 180 mm journal maximum), TIFF RGB without alpha at 600 dpi + vector PDF + PNG 300 dpi.
Numbering follows the order of citation: Fig 1 = 3-D renders on the closed fsaverage pial surface (medial wall grey),
Fig 2 = clustering, Fig 3 = alignment, Fig 4 = occupancy, Fig 5 = synthesis.
Run: python figuras_fase3.py  (matplotlib, scipy, numpy, pillow; reads ../salidas/render_fsavg from render_superficie.py)"""
import os as _os  # repository configuration: DATA_DIR = folder with the downloaded inputs (see README, "Configuration")
DATA_DIR = _os.environ.get("DATA_DIR", _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "../..", "data_external")))
REPO_DIR = _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "../.."))
import csv, io, json, textwrap
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import colormaps
from matplotlib.colors import Normalize
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch
from PIL import Image
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster
from scipy.spatial.distance import squareform

AQUI = Path(__file__).resolve().parent
EXTRA = AQUI.parent
FIG = EXTRA.parent / "figuras"; FIG.mkdir(exist_ok=True)
REN = EXTRA / "salidas" / "render_fsavg"
ESC = json.loads((REN / "escala_mm_por_px.json").read_text())
RES = json.loads(Path(_os.path.join(DATA_DIR, "resultados/04_codigo/salidas/04_results.json")).read_text(encoding="utf-8"))
DEC = list(csv.DictReader(open(EXTRA / "codigo_original_copia" / "04_codigo" / "04_decomposicion_dominante.csv", encoding="utf-8-sig")))
MM = 1 / 25.4
W = 165
FS = 8
plt.rcParams.update({"font.family": "Arial", "font.size": FS, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                     "xtick.major.size": 2.5, "ytick.major.size": 2.5, "pdf.fonttype": 42, "axes.labelsize": FS, "xtick.labelsize": FS,
                     "ytick.labelsize": FS, "legend.fontsize": FS})
OI = {"black": "#000000", "orange": "#E69F00", "sky": "#56B4E9", "green": "#009E73", "blue": "#0072B2", "verm": "#D55E00", "purple": "#CC79A7"}


def guardar(fig, nombre, tif=True):
    buf = io.BytesIO(); fig.savefig(buf, format="png", dpi=600, facecolor="white"); buf.seek(0)
    im = Image.open(buf).convert("RGB")           # flatten, no alpha
    im.save(FIG / f"{nombre}.tif", dpi=(600, 600), compression="tiff_lzw")
    im.resize((int(im.width / 2), int(im.height / 2)), Image.LANCZOS).save(FIG / f"{nombre}.png", dpi=(300, 300))
    fig.savefig(FIG / f"{nombre}.pdf", facecolor="white")
    plt.close(fig)


def letra(fig_or_ax, x, y, t, fig=None):
    (fig or fig_or_ax).text(x, y, t, fontsize=9, fontweight="bold", va="top")


# ---------------------------------------------------------------- 3-D grids
NOMV = {"L_lateral": "Left lateral", "L_medial": "Left medial", "R_medial": "Right medial", "R_lateral": "Right lateral",
        "dorsal": "Dorsal", "ventral": "Ventral"}
ORI = {"L_lateral": ("A", "P"), "L_medial": ("P", "A"), "R_medial": ("A", "P"), "R_lateral": ("P", "A")}
TARGET_LABEL = {"alpha1A": "α1A (ADRA1A)", "alpha2A": "α2A (ADRA2A)", "sigma1": "σ1 (SIGMAR1)", "5-HT2C": "5-HT2C (HTR2C)",
                "5-HT3": "5-HT3 (HTR3A)", "5-HT7": "5-HT7 (HTR7)", "H1": "H1 (HRH1)", "M3": "M3 (CHRM3)"}


def recorte(ruta, margen=8):
    a = np.asarray(Image.open(ruta).convert("RGB"))
    ys, xs = np.where((a < 245).any(axis=2))
    return a[max(ys.min() - margen, 0):ys.max() + margen, max(xs.min() - margen, 0):xs.max() + margen]


def rejilla(filas, vistas, salida, h_cel, barras, left_mm=24, orient=True):
    nr, nc = len(filas), len(vistas)
    top_mm, bot_mm = 7, 24 if len(barras) == 1 else 27
    H = h_cel * nr + top_mm + bot_mm
    fig = plt.figure(figsize=(W * MM, H * MM))
    left = left_mm / W; w = (1 - left - 0.005) / nc; h = h_cel / H
    for i, (col, et) in enumerate(filas):
        for j, v in enumerate(vistas):
            ax = fig.add_axes([left + j * w, 1 - (top_mm / H) - (i + 1) * h, w * 0.99, h * 0.97])
            img = recorte(REN / f"{col}_{v}.png"); ax.imshow(img); ax.set_aspect("equal"); ax.axis("off")
            if i == 0:
                ax.set_title(NOMV[v], fontsize=FS, pad=2)
                ih, iw = img.shape[:2]
                if j == 0 or v == "dorsal":
                    bar = 20 / ESC[v]
                    ax.plot([4, 4 + bar], [ih - 3, ih - 3], color="k", lw=1.2, solid_capstyle="butt", clip_on=False)
                    ax.text(8 + bar, ih - 3, "20 mm", ha="left", va="center", fontsize=FS, bbox=dict(facecolor="white", edgecolor="none", pad=0.6))
                if orient and v in ORI:
                    if ORI[v][0] == "A": ax.text(2, 4, "A", fontsize=FS, fontweight="bold", va="top", ha="left")
                    else: ax.text(iw - 2, 4, "A", fontsize=FS, fontweight="bold", va="top", ha="right")
                elif orient:
                    ax.text(iw / 2, 4, "A", fontsize=FS, fontweight="bold", va="top", ha="center")
                    l, r = ("L", "R") if v == "dorsal" else ("R", "L")
                    ax.text(2, ih / 2, l, fontsize=FS, fontweight="bold", va="center", ha="left")
                    ax.text(iw - 2, ih / 2, r, fontsize=FS, fontweight="bold", va="center", ha="right")
        fig.text(left - 0.008, 1 - (top_mm / H) - (i + 0.5) * h, et, ha="right", va="center", fontsize=FS, fontweight="bold")
    nb = len(barras)
    for k, (lab, vmax) in enumerate(barras):
        x0 = (0.20 if nb == 1 else 0.14 + k * 0.45)
        cax = fig.add_axes([x0, 12 / H, 0.30 if nb == 1 else 0.27, 2.4 / H])
        cb = fig.colorbar(plt.cm.ScalarMappable(Normalize(-vmax, vmax), colormaps["RdBu_r"]), cax=cax, orientation="horizontal")
        cb.set_label(lab, fontsize=FS, labelpad=1); cb.ax.tick_params(labelsize=FS, width=0.5, length=2); cb.outline.set_linewidth(0.5)
    fig.patches.append(Patch(facecolor="#B8B8B8", edgecolor="none", transform=fig.transFigure, figure=fig)) if False else None
    gax = fig.add_axes([0.66 if nb == 1 else 0.03, 1.2 / H, 0.03, 2.4 / H]); gax.add_patch(plt.Rectangle((0, 0), 1, 1, color="#B8B8B8")); gax.axis("off")
    fig.text((0.66 if nb == 1 else 0.03) + 0.04, 2.4 / H, "Medial wall (no data)", fontsize=FS, va="center")
    guardar(fig, salida)


def fig_3d():
    v4 = ["L_lateral", "L_medial", "R_medial", "R_lateral"]
    filas = [(f"drug_{d}", d) for d in ("Bupropion", "Mirtazapine", "Psilocin", "Amitriptyline", "Escitalopram", "Ketamine")]
    filas.append(("ENIGMA_MDD_adult_d", "Adult MDD\n(Cohen's d)"))
    rejilla(filas, v4, "Figure1", 24.5, (("Predicted action (z), rows 1–6", 2.5), ("Cohen's d, adult MDD", 0.15)))
    global W
    W = 152  # supplement text block is 152 mm wide
    v6 = ["L_lateral", "L_medial", "R_medial", "R_lateral", "dorsal", "ventral"]
    dr = ["Fluoxetine", "Sertraline", "Paroxetine", "Citalopram", "Escitalopram", "Venlafaxine", "Duloxetine", "Amitriptyline",
          "Nortriptyline", "Clomipramine", "Mirtazapine", "Bupropion", "Ketamine", "Psilocin"]
    for k in range(2):
        rejilla([(f"drug_{d}", d) for d in dr[7 * k:7 * k + 7]], v6, f"SupplementaryFigure1_part{k + 1}", 21,
                (("Predicted action (z)", 2.5),), left_mm=22, orient=(k == 0))
    cols = next(csv.reader(open(EXTRA / "salidas" / "extra01_mapas_68_regiones.csv", encoding="utf-8-sig")))
    tg = [c for c in cols if c.startswith("target_") and c[7:] not in ("CB1", "GABAA", "KOR", "MOR", "a4b2")]
    assert len(tg) == 21
    for k in range(3):
        rejilla([(c, TARGET_LABEL.get(c[7:], c[7:])) for c in tg[7 * k:7 * k + 7]], v6, f"SupplementaryFigure2_part{k + 1}", 21,
                (("Target density (z)", 2.5),), left_mm=26, orient=(k == 0))
    W = 165


# ---------------------------------------------------------------- Fig 2 clustering
def fig_cluster():
    drugs = RES["drugs"]; S = np.array(RES["similarity"])
    Z = linkage(squareform(1 - S, checks=False), "average")
    k = 6
    thr = (Z[-(k - 1), 2] + Z[-k, 2]) / 2
    fig = plt.figure(figsize=(W * MM, 80 * MM))
    bt, hh = 0.33, 0.64
    axd = fig.add_axes([0.01, bt, 0.34, hh])
    d = dendrogram(Z, labels=[x.title() for x in drugs], ax=axd, orientation="left", color_threshold=Z[-(k - 1), 2] - 1e-9,
                   above_threshold_color="#777777", link_color_func=None)
    axd.axvline(Z[-(k - 1), 2] - 1e-3 if False else thr, color="k", ls=":", lw=0.8)
    # recolour with colour-blind safe palette
    pal = [OI["orange"], OI["green"], OI["sky"], OI["purple"], OI["verm"], OI["blue"]]
    for i, c in enumerate(sorted({c for c in d["color_list"] if c != "#777777"})):
        pass
    axd.set_yticklabels(axd.get_yticklabels(), fontsize=FS)
    axd.yaxis.tick_right(); axd.tick_params(axis="y", length=0, pad=2)
    for s in ("top", "left", "right"): axd.spines[s].set_visible(False)
    axd.set_xlabel("1 − ρ (average linkage)", fontsize=FS)
    axd.set_xlim(Z[:, 2].max() * 1.03, 0)
    leaves = d["leaves"][::-1]  # top to bottom
    M = S[np.ix_(leaves, leaves)]
    axh = fig.add_axes([0.50, bt, 0.38, hh])
    im = axh.imshow(M, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    axh.set_xticks(range(len(leaves))); axh.set_xticklabels([drugs[i].title() for i in leaves], rotation=90, fontsize=FS)
    axh.set_yticks([]); axh.tick_params(axis="x", length=2)
    cax = fig.add_axes([0.915, bt, 0.018, hh])
    cb = fig.colorbar(im, cax=cax); cb.set_label("Spearman ρ", fontsize=FS); cb.ax.tick_params(labelsize=FS)
    cb.set_ticks([-1, -0.5, 0, 0.5, 1])
    fig.text(0.005, 0.99, "a", fontsize=9, fontweight="bold", va="top"); fig.text(0.46, 0.99, "b", fontsize=9, fontweight="bold", va="top")
    guardar(fig, "Figure2")


# ---------------------------------------------------------------- Fig 3
VARQ = {"Mirtazapine": .305, "Psilocin": .173, "Bupropion": .001, "Amitriptyline": .221, "Nortriptyline": .336, "Venlafaxine": .336,
        "Fluoxetine": .371, "Ketamine": .173, "Citalopram": .392, "Clomipramine": .392, "Sertraline": .392, "Escitalopram": .479,
        "Paroxetine": .479, "Duloxetine": .928}


def fig_align():
    en = sorted(RES["enigma"], key=lambda f: f["rho_MDD"])
    fig = plt.figure(figsize=(W * MM, 86 * MM))
    a1 = fig.add_axes([0.17, 0.20, 0.25, 0.76])
    y = np.arange(len(en))
    cols = [OI["verm"] if f["q_spin"] < 0.05 else "#9AA7B4" for f in en]
    a1.barh(y, [f["rho_MDD"] for f in en], color=cols, height=0.8)
    for i, f in enumerate(en):
        if VARQ[f["drug"]] < 0.05:
            a1.text(f["rho_MDD"] - 0.012, i, "†", ha="right", va="center", fontsize=FS + 1)
    a1.set_yticks(y); a1.set_yticklabels([f["drug"] for f in en], fontsize=FS); a1.invert_yaxis()
    a1.set_xlim(-0.68, 0); a1.set_xlabel("Spearman ρ with adult MDD\nthickness map", fontsize=FS)
    a1.spines[["top", "right"]].set_visible(False)
    dec = [r for r in DEC if r["drug"] in ("Mirtazapine", "Psilocin", "Bupropion", "Amitriptyline", "Nortriptyline", "Fluoxetine", "Citalopram")]
    order = ["Mirtazapine", "Psilocin", "Bupropion", "Amitriptyline", "Nortriptyline", "Fluoxetine", "Citalopram"]
    dec = sorted(dec, key=lambda r: order.index(r["drug"]))
    a2 = fig.add_axes([0.675, 0.20, 0.24, 0.76])
    for i, r in enumerate(dec):
        f, d_, w_ = float(r["full_rho"]), float(r["dominant_only_rho"]), float(r["without_dominant_rho"])
        a2.plot([min(f, d_, w_), max(f, d_, w_)], [i, i], color="#BBBBBB", lw=1, zorder=1)
        a2.scatter(f, i, s=26, color="k", zorder=3, label="Full drug map" if i == 0 else None)
        a2.scatter(d_, i, s=30, marker="s", facecolor="white", edgecolor=OI["blue"], linewidth=1.3, zorder=3, label="Dominant target alone" if i == 0 else None)
        a2.scatter(w_, i, s=30, marker="^", color=OI["orange"], zorder=3, label="Without dominant target" if i == 0 else None)
        a2.text(0.62, i, f"{float(r['p_random_pharmacology_rho_le_obs']):.2f}", va="center", ha="center", fontsize=FS)
    a2.text(0.62, -0.95, "p,\nrandom\ntargets", ha="center", va="bottom", fontsize=FS, style="italic", linespacing=0.95)
    a2.set_yticks(range(len(dec))); a2.set_yticklabels([f"{r['drug']} ({r['dominant_target']})" for r in dec], fontsize=FS)
    a2.yaxis.set_tick_params(pad=1)
    a2.set_ylim(len(dec) - 0.5, -1.6)
    a2.axvline(0, color="k", lw=0.6); a2.set_xlim(-0.72, 0.75); a2.set_xticks([-0.6, -0.3, 0, 0.3])
    a2.set_xlabel("Spearman ρ with adult MDD\nthickness map", fontsize=FS, x=0.4)
    a2.spines[["top", "right"]].set_visible(False)
    h, l = a2.get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.69, -0.01), fontsize=FS, handletextpad=0.2, columnspacing=1)
    fig.text(0.01, 0.99, "a", fontsize=9, fontweight="bold", va="top"); fig.text(0.47, 0.99, "b", fontsize=9, fontweight="bold", va="top")
    guardar(fig, "Figure3")


# ---------------------------------------------------------------- Fig 4
def fig_occ():
    cols = ["SERT", "NET", "DAT", "H1", "M1", "M3", "alpha1A", "alpha2A", "5-HT2A", "5-HT2C", "NMDA"]
    etiq = ["SERT", "NET", "DAT", "H1", "M1", "M3", "α1A", "α2A", "5-HT2A", "5-HT2C", "NMDA"]
    occ = RES["occupancy"]
    filas = RES["side_effect_occupancy"]
    H = np.array([[occ[f["drug"].upper()].get(c, np.nan) if c == "alpha2A" else (np.nan if f[c] is None else f[c]) for c in cols] for f in filas], float)
    fig, ax = plt.subplots(figsize=(W * MM, 100 * MM))
    ax.set_facecolor("#E6E6E6")
    im = ax.imshow(np.ma.masked_invalid(H), cmap="viridis", vmin=0, vmax=1, aspect="auto")
    for i in range(H.shape[0]):
        for j in range(H.shape[1]):
            if np.isfinite(H[i, j]):
                ax.text(j, i, f"{100 * H[i, j]:.0f}", ha="center", va="center", fontsize=FS, color="w" if H[i, j] < 0.6 else "k")
            else:
                ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, fill=False, hatch="////", lw=0, edgecolor="#9A9A9A"))
    ax.set_xticks(range(len(cols))); ax.set_xticklabels(etiq, rotation=45, ha="right", fontsize=FS)
    ax.set_yticks(range(len(filas))); ax.set_yticklabels([f["drug"] for f in filas], fontsize=FS); ax.tick_params(length=0)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02); cb.set_label("Predicted occupancy (%)", fontsize=FS)
    cb.set_ticks([0, .25, .5, .75, 1]); cb.set_ticklabels(["0", "25", "50", "75", "100"]); cb.ax.tick_params(labelsize=FS); cb.outline.set_linewidth(0.5)
    fig.tight_layout()
    guardar(fig, "Figure4")


# ---------------------------------------------------------------- Fig 5
def caja(ax, x, y, w, h, titulo, lineas, color, wrap):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.003,rounding_size=0.01", lw=0.8, edgecolor=color, facecolor=color + "26"))
    ax.text(x + 0.010, y + h - 0.014, titulo, fontsize=FS, fontweight="bold", va="top")
    t = []
    for l in lineas:
        ww = textwrap.wrap(l, wrap, subsequent_indent="   ")
        t.extend(ww)
    ax.text(x + 0.010, y + h - 0.014 - 0.046, "\n".join(t), fontsize=FS, va="top", linespacing=1.25)


def fig_synth():
    e = {f["drug"]: f for f in RES["enigma"]}
    mir, ami = e["Mirtazapine"]["rho_MDD"], e["Amitriptyline"]["rho_MDD"]
    fig = plt.figure(figsize=(W * MM, 132 * MM))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    fl = lambda a, b: ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=8, lw=0.9, color="#444444"))
    ax.text(0.01, 0.995, "a  Model", fontsize=9, fontweight="bold", va="top")
    caja(ax, 0.01, 0.80, 0.30, 0.17, "In vitro affinities", ["PDSP Ki, 14 drugs × 21 targets; geometric mean, human preferred"], OI["blue"], 30)
    caja(ax, 0.01, 0.61, 0.30, 0.17, "Clinical calibration", ["Free concentration set so that the primary target reaches its clinical (PET-based or assumed) occupancy"], OI["blue"], 30)
    caja(ax, 0.345, 0.72, 0.30, 0.25, "Predicted occupancy", ["C/(C + Ki) for every target × z-scored density: 13 normative PET maps and 8 gene-expression maps (68 Desikan–Killiany regions)"], OI["green"], 30)
    caja(ax, 0.345, 0.60, 0.30, 0.10, "Predicted action map", ["Σ occupancy × density"], OI["green"], 30)
    fl((0.31, 0.885), (0.345, 0.85)); fl((0.31, 0.695), (0.345, 0.79))
    ax.text(0.675, 0.995, "b  Tests against MDD map", fontsize=9, fontweight="bold", va="top")
    caja(ax, 0.675, 0.80, 0.315, 0.17, "Spatial nulls", ["Spin test (10,000 rotations); variogram surrogates; FDR across 14 drugs"], OI["orange"], 31)
    caja(ax, 0.675, 0.61, 0.315, 0.17, "Specificity, uncertainty", ["Target-reassignment null (10,000); Monte Carlo (1,000 draws)"], OI["orange"], 31)
    fl((0.645, 0.655), (0.675, 0.80)) if False else fl((0.645, 0.66), (0.675, 0.70))
    ax.text(0.01, 0.53, "c  Findings", fontsize=9, fontweight="bold", va="top")
    caja(ax, 0.01, 0.03, 0.485, 0.46, "Drug maps restate single target maps", [
        "• Each aligned map ≈ one target map (ρ 0.74–0.98: DAT, H1 expression, 5-HT1A)",
        f"• 4 maps aligned with thinning under spin nulls (ρ {mir:.2f} to {ami:.2f})".replace("-", "−"),
        "• Only bupropion survived both nulls (variogram q = 0.001)",
        "• No drug beat the target-reassignment null (p ≥ 0.10)",
        "• No link with efficacy (BF10 = 0.26); H1 occupancy was associated with weight change (ρ = 0.68, 10 drugs; p = 0.12 without mirtazapine; exploratory)",
        "• Aligned maps rest on low-signal (DAT) or expression-based (H1) target maps"], OI["verm"], 47)
    ax.text(0.51, 0.53, "d  Use of this work", fontsize=9, fontweight="bold", va="top")
    caja(ax, 0.51, 0.03, 0.48, 0.46, "What readers can do with it", [
        "• Read overlap between a drug map and a disorder map as a property of its dominant target unless shown otherwise",
        "• Use target-reassignment nulls as a minimum test for any receptor-weighted drug map",
        "• Use open occupancy estimates to compare off-target (H1, muscarinic, α1) engagement, including drugs without PET",
        "• Validate against measured drug effects (pharmacological MRI)"], OI["purple"], 46)
    guardar(fig, "Figure5_synthesis")


# ---------------------------------------------------------------- Supp Fig 3
def sup3():
    global W
    W = 152
    pw = json.loads(Path(_os.path.join(DATA_DIR, "resultados/04_codigo/salidas/pillinger_weight.json")).read_text(encoding="utf-8"))
    occ = RES["occupancy"]
    pts = [(d.title(), 100 * occ[d.upper()]["H1"], v[0], v[1], v[2]) for d, v in pw.items() if d.upper() in occ and "H1" in occ[d.upper()]]
    rows = list(csv.DictReader(open(EXTRA / "salidas" / "extra01_sin_SERT.csv", encoding="utf-8-sig")))
    fig = plt.figure(figsize=(W * MM, 98 * MM))
    ax = fig.add_axes([0.085, 0.28, 0.40, 0.66])
    low = sorted([p for p in pts if p[1] < 10], key=lambda p: p[2])
    ys = np.linspace(-1.05, 0.55, len(low))
    for n, x, y, lo, hi in pts:
        ax.errorbar(x, y, yerr=[[y - lo], [hi - y]], fmt="o", ms=3.5, color=OI["blue"], ecolor="#888888", elinewidth=0.7, capsize=1.5, zorder=3)
    for (n, x, y, lo, hi), yl in zip(low, ys):
        ax.annotate(n, (x, y), xytext=(24, yl), textcoords="data", fontsize=FS, va="center", arrowprops=dict(arrowstyle="-", lw=0.4, color="#777777"))
    for n, x, y, lo, hi in pts:
        if x >= 10:
            ax.annotate(n, (x, y), xytext=(-4, 8), textcoords="offset points", fontsize=FS, ha="right")
    ax.axhline(0, color="k", lw=0.5, ls=":"); ax.set_xlim(-3, 108); ax.set_ylim(-1.35, 3.0)
    ax.set_xlabel("Predicted H1 occupancy (%)", fontsize=FS); ax.set_ylabel("Weight change vs placebo (kg, 95% CI)", fontsize=FS)
    ax.spines[["top", "right"]].set_visible(False)
    ax2 = fig.add_axes([0.70, 0.28, 0.28, 0.66])
    y = np.arange(len(rows))
    ax2.scatter([float(r["rho_full"]) for r in rows], y, s=18, color="k", zorder=3, label="Full drug map")
    ax2.scatter([float(r["rho_without_SERT"]) for r in rows], y, s=22, marker="^", color=OI["verm"], zorder=3, label="Without SERT")
    for i, r in enumerate(rows):
        ax2.plot([float(r["rho_full"]), float(r["rho_without_SERT"])], [i, i], color="#BBBBBB", lw=1, zorder=1)
    ax2.axvline(float(rows[0]["rho_SERT_alone"]), color=OI["blue"], lw=1, ls="--", label="SERT alone")
    ax2.axvline(0, color="k", lw=0.5)
    ax2.set_yticks(y); ax2.set_yticklabels([r["drug"] for r in rows], fontsize=FS); ax2.invert_yaxis()
    ax2.set_xlabel("Spearman ρ with adult MDD\nthickness map", fontsize=FS)
    ax2.spines[["top", "right"]].set_visible(False)
    h, l = ax2.get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.80, -0.005), fontsize=FS, handletextpad=0.2, columnspacing=0.6)
    fig.text(0.005, 0.995, "a", fontsize=9, fontweight="bold", va="top"); fig.text(0.585, 0.995, "b", fontsize=9, fontweight="bold", va="top")
    guardar(fig, "SupplementaryFigure3")
    W = 165


if __name__ == "__main__":
    import sys
    which = sys.argv[1:] or ["3d", "cluster", "align", "occ", "synth", "sup3"]
    {"3d": fig_3d, "cluster": fig_cluster, "align": fig_align, "occ": fig_occ, "synth": fig_synth, "sup3": sup3}.__getitem__
    for w in which:
        {"3d": fig_3d, "cluster": fig_cluster, "align": fig_align, "occ": fig_occ, "synth": fig_synth, "sup3": sup3}[w](); print("ok", w, flush=True)
