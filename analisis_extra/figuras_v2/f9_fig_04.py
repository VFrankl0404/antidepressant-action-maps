"""Article 04, figures v2: new Fig. 1 (drug | dominant target | thinning triplets on the surface), Fig. 2 (clustering, deuteranopia-safe,
cut vs merge heights), Fig. 3 (a: forest with Monte Carlo interval, reassignment null and proportion of draws with q < .05; b: dominant-target
decomposition including all five SSRIs without SERT). Inputs: stored per-region maps and the stored statistics of the 04 analysis."""
import json
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from scipy.cluster.hierarchy import linkage, dendrogram
from scipy.spatial.distance import squareform
import matplotlib, matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from fig_comun import *

HERE = Path(__file__).resolve().parent
EXTRA = HERE.parent
SAL = EXTRA / "salidas"; COD = EXTRA / "codigo_original_copia" / "04_codigo"
T = pd.read_csv(SAL / "extra01_mapas_68_regiones.csv", encoding="utf-8-sig", index_col=0)
DEC = pd.read_csv(COD / "04_decomposicion_dominante.csv", encoding="utf-8-sig").set_index("drug")
MC = pd.read_csv(COD / "04_montecarlo_alignment.csv", encoding="utf-8-sig").set_index("drug")
VAR = pd.read_csv(COD / "04_variantes_ponderacion.csv", encoding="utf-8-sig")
QSP = VAR[VAR.variant == "z (primary)"].set_index("drug")["q_spin"]
NUL = pd.read_csv(EXTRA / "salidas" / "h2_nulo_reasignacion.csv", encoding="utf-8-sig").set_index("drug")
CO = pd.read_csv(COD / "04_coclustering_k6.csv", encoding="utf-8-sig", index_col=0)
BLUE2 = "#0072B2"; ORG = "#E69F00"
z = lambda v: (np.asarray(v, float) - np.mean(v)) / np.std(v)


def fig1():
    d = T["ENIGMA_MDD_adult_d"].values
    thin = z(-d)
    rows = [("Bupropion", "DAT"), ("Mirtazapine", "H1"), ("Psilocin", "5-HT1A")]
    fig = plt.figure(figsize=(190 * MM, 150 * MM))
    xs = [0.095, 0.375, 0.655]; w = 0.28; hh = 0.25; y0s = [0.72, 0.46, 0.20]
    heads = ["Predicted drug action (z)", "Dominant target map (z)", "Cortical thinning, \u2212d (z)"]
    for x, t in zip(xs, heads):
        fig.text(x + w / 2, 0.985, t, ha="center", va="top", fontsize=8, fontweight="bold")
    for i, ((drug, tgt), y0) in enumerate(zip(rows, y0s)):
        vals = [T["drug_" + drug].values, T["target_" + tgt].values, thin]
        for k, (x, v) in enumerate(zip(xs, vals)):
            brain_row(fig, x, y0, w, hh, z(v), "RdBu_r", -2.5, 2.5, ap=True, vistas=(i == 0), hemi_titles=False, lados=("L",))
        fig.text(0.008, y0 + hh * 0.55, f"{drug}\n({tgt})", ha="left", va="center", fontsize=8, fontweight="bold")
        r = DEC.loc[drug]
        q = QSP[drug]
        import re as _re
        mn = lambda t: _re.sub(r"(?<== )-(?=\d)", "\u2212", t)
        l1 = f"Drug map vs {tgt} map: \u03c1 = {r.corr_drugmap_vs_dominant:.2f}.  Drug map vs MDD map (Cohen's d): \u03c1 = {r.full_rho:.2f}, spin-test p = {r.full_p_spin:.3f} (q = {q:.3f})."
        l2 = f"{tgt} map alone vs MDD map: \u03c1 = {r.dominant_only_rho:.2f}, spin-test p = {r.dominant_only_p_spin:.3f}.  Random-target null: p = {r.p_random_pharmacology_rho_le_obs:.2f}."
        fig.text(xs[0], y0 - 0.002, mn(l1) + "\n" + mn(l2), ha="left", va="top", fontsize=8, linespacing=1.35)
    cax = fig.add_axes([0.30, 0.065, 0.40, 0.014])
    sm = matplotlib.cm.ScalarMappable(norm=matplotlib.colors.Normalize(-2.5, 2.5), cmap="RdBu_r")
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal"); cb.set_ticks([-2, -1, 0, 1, 2]); cb.outline.set_linewidth(0.5)
    cb.ax.tick_params(labelsize=8, width=0.5, length=2); cb.set_label("z-score across the 68 regions (red: higher predicted action / density, or thinner cortex)", fontsize=8)
    print(guardar(fig, "Figure1", dpi=600, tight=True))


def fig2():
    dr = [c for c in T.columns if c.startswith("drug_")]; names = [c[5:] for c in dr]
    R = spearmanr(T[dr].values).statistic
    D = 1 - R; np.fill_diagonal(D, 0)
    Zl = linkage(squareform(D, checks=False), "average")
    hts = Zl[:, 2]
    SERT = {"Fluoxetine", "Sertraline", "Paroxetine", "Citalopram", "Escitalopram", "Venlafaxine", "Duloxetine", "Clomipramine"}
    PAIR = {"Mirtazapine", "Amitriptyline"}
    n = len(names); members = {i: {names[i]} for i in range(n)}
    for k, row in enumerate(Zl):
        members[n + k] = members[int(row[0])] | members[int(row[1])]
    def col(k):
        m = members[k]
        return ORG if m <= SERT else BLUE2 if m <= PAIR else "#7A7A7A"
    fig = plt.figure(figsize=(190 * MM, 120 * MM))
    axd = fig.add_axes([0.02, 0.36, 0.22, 0.62])
    dd = dendrogram(Zl, orientation="right", no_labels=True, link_color_func=col, ax=axd, above_threshold_color="#7A7A7A")
    for c in axd.collections:
        c.set_linewidth(1.6)
    order = [int(i) for i in dd["leaves"]]; lab = [names[i] for i in order]
    axd.set_xlim(0.72, 0); axd.invert_yaxis() if False else None
    axd.axvline(0.25, color="black", ls=":", lw=1.0)
    axd.text(0.25, -0.2 * 0 + axd.get_ylim()[1] * 1.0, "", fontsize=8)
    axd.spines[["top", "right", "left"]].set_visible(False); axd.set_yticks([])
    axd.set_xlabel("1 \u2212 \u03c1 (average linkage)")
    axd.set_xticks([0.6, 0.4, 0.2, 0.0])
    # annotate the two merges that straddle the cut
    axd.annotate("merges at 0.245\nand 0.253;\ncut at 0.25", xy=(0.25, 1), xytext=(0.5, 5.8), textcoords="data", fontsize=8, va="center", ha="center") if False else None
    fig.text(0.02, 0.235, "Dotted line: six-cluster cut\nat 1 \u2212 \u03c1 = 0.25, between two\nmerges (mirtazapine\u2013amitriptyline,\n0.245; bupropion joins the SERT\nblock, 0.253).", fontsize=8, va="top", linespacing=1.3)
    axh = fig.add_axes([0.37, 0.36, 0.46, 0.62])
    order = order[::-1]; lab = lab[::-1]
    M = R[np.ix_(order, order)]
    im = axh.imshow(M, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    axh.set_yticks(range(n)); axh.set_yticklabels(lab); axh.set_xticks(range(n)); axh.set_xticklabels(lab, rotation=90)
    axh.tick_params(length=2, width=0.5)
    cax = fig.add_axes([0.87, 0.36, 0.02, 0.62])
    cb = fig.colorbar(im, cax=cax); cb.set_label("Spearman \u03c1 between predicted action maps", fontsize=8); cb.set_ticks([-1, -0.5, 0, 0.5, 1]); cb.outline.set_linewidth(0.5)
    letra(fig, "a", 0.0, 1.0); letra(fig, "b", 0.34, 1.0)
    print(guardar(fig, "Figure2", dpi=600, tight=True))
    blk = [c for c in CO.columns if c in ("Fluoxetine", "Sertraline", "Paroxetine", "Citalopram", "Escitalopram", "Venlafaxine", "Duloxetine", "Clomipramine")]
    return {"merge_heights_near_cut": [round(float(h), 3) for h in hts[-6:]], "coassign_bupropion_with_SERT_block_mean": round(float(CO.loc["Bupropion", blk].mean()), 3),
            "coassign_bupropion_with_SERT_block_min": round(float(CO.loc["Bupropion", blk].min()), 3), "coassign_bupropion_with_SERT_block_max": round(float(CO.loc["Bupropion", blk].max()), 3),
            "coassign_mirtazapine_amitriptyline": round(float(CO.loc["Mirtazapine", "Amitriptyline"]), 3)}


def fig3():
    fig = plt.figure(figsize=(190 * MM, 112 * MM))
    # ---- a: forest
    order = list(MC.sort_values("rho_primary").index)
    axa = fig.add_axes([0.115, 0.20, 0.34, 0.74]); n = len(order); yy = np.arange(n)[::-1]
    sig = {d: QSP[d] < 0.05 for d in order}
    for y, d in zip(yy, order):
        axa.add_patch(plt.Rectangle((NUL.loc[d, "null_2_5"], y - 0.36), NUL.loc[d, "null_97_5"] - NUL.loc[d, "null_2_5"], 0.72, fc="#E3E3E3", ec="none", zorder=1))
        axa.plot([MC.loc[d, "rho_mc_2.5"], MC.loc[d, "rho_mc_97.5"]], [y, y], color=BLUE2, lw=2.0, zorder=3, solid_capstyle="butt")
        axa.plot(MC.loc[d, "rho_mc_median"], y, marker="|", ms=9, mew=1.6, color=BLUE2, zorder=4)
        c = VERM if sig[d] else "#6E6E6E"
        axa.plot(MC.loc[d, "rho_primary"], y, marker="o", ms=6.5, color=c, mec="black", mew=0.5, zorder=5)
        if d == "Bupropion":
            axa.text(-0.67, y, "\u2020", ha="center", va="center", fontsize=8)
    axa.axvline(0, color="black", lw=0.7)
    axa.set_yticks(yy); axa.set_yticklabels(order); axa.set_ylim(-0.7, n - 0.3)
    axa.set_xlim(-0.7, 0.4); axa.set_xlabel("Spearman \u03c1 with adult MDD thickness map")
    axa.spines[["top", "right"]].set_visible(False); axa.tick_params(axis="y", length=0)
    # right-hand columns
    for y, d in zip(yy, order):
        axa.text(0.43, y, f"{100 * MC.loc[d, 'prop_q_spin_lt_0.05']:.0f}%", ha="center", va="center", fontsize=8, transform=axa.transData, clip_on=False)
    axa.text(0.43, n - 0.1, "Draws with\nq < .05", ha="center", va="bottom", fontsize=8, clip_on=False, linespacing=1.15)
    letra(fig, "a", 0.0, 0.995)
    # ---- b: decomposition
    ordb = ["Mirtazapine", "Psilocin", "Bupropion", "Amitriptyline", "Nortriptyline", "Fluoxetine", "Sertraline", "Paroxetine", "Citalopram", "Escitalopram"]
    axb = fig.add_axes([0.665, 0.20, 0.24, 0.74]); nb = len(ordb); yb = np.arange(nb)[::-1]
    for y, d in zip(yb, ordb):
        r = DEC.loc[d]
        vals = [r.full_rho, r.dominant_only_rho, r.without_dominant_rho]
        axb.plot([min(vals), max(vals)], [y, y], color="#BBBBBB", lw=1.2, zorder=1)
        axb.plot(r.full_rho, y, "o", color="black", ms=5.5, zorder=3)
        axb.plot(r.dominant_only_rho, y, "s", mfc="white", mec=BLUE2, mew=1.4, ms=6, zorder=4)
        axb.plot(r.without_dominant_rho, y, "^", color=ORG, ms=6.5, zorder=3)
        axb.text(0.43, y, f"{r.p_random_pharmacology_rho_le_obs:.2f}", ha="center", va="center", fontsize=8, clip_on=False)
    axb.text(0.43, nb - 0.1, "p, random\ntargets", ha="center", va="bottom", fontsize=8, clip_on=False, linespacing=1.15)
    axb.axvline(0, color="black", lw=0.7)
    axb.set_yticks(yb); axb.set_yticklabels([f"{d} ({DEC.loc[d, 'dominant_target']})" for d in ordb]); axb.set_ylim(-0.7, nb - 0.3)
    axb.set_xlim(-0.7, 0.4); axb.set_xlabel("Spearman \u03c1 with adult MDD thickness map")
    axb.spines[["top", "right"]].set_visible(False); axb.tick_params(axis="y", length=0)
    axb.axhline(4.5, color="#999999", lw=0.5, ls=":")
    letra(fig, "b", 0.525, 0.995)
    h1 = [Patch(fc="#E3E3E3", label="Random-target null (95% range)"), Line2D([], [], color=BLUE2, lw=2, marker="|", ms=8, mew=1.6, label="Monte Carlo median and 95% interval"),
          Line2D([], [], marker="o", ls="", mfc=VERM, mec="black", label="Observed, spin q < .05"), Line2D([], [], marker="o", ls="", mfc="#6E6E6E", mec="black", label="Observed, q \u2265 .05")]
    fig.legend(handles=h1, loc="lower left", bbox_to_anchor=(0.0, 0.0), ncol=2, frameon=False, fontsize=8, columnspacing=1.2, handletextpad=0.5)
    h2 = [Line2D([], [], marker="o", ls="", color="black", label="Full drug map"), Line2D([], [], marker="s", ls="", mfc="white", mec=BLUE2, mew=1.4, label="Dominant target alone"),
          Line2D([], [], marker="^", ls="", color=ORG, label="Without dominant target")]
    fig.legend(handles=h2, loc="lower left", bbox_to_anchor=(0.50, 0.0), ncol=2, frameon=False, fontsize=8, columnspacing=1.0, handletextpad=0.4)
    print(guardar(fig, "Figure3", dpi=600, tight=True))


if __name__ == "__main__":
    fig1(); info = fig2(); fig3()
    (EXTRA / "salidas" / "f9_log.json").write_text(json.dumps({"fig": LOG, "fig2": info}, indent=1), encoding="utf-8")
    print(info)
