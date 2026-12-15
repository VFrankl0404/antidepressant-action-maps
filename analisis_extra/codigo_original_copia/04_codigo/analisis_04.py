"""Project 04 — Pharmacological brain atlas of antidepressants. Reproduces tables and figures of 04_extended_results.docx.

Model: occupancy(d) = C / (C + Ki_d) for each drug-target pair (one-site model), with the free concentration C calibrated so that
the primary target reaches its clinically reported occupancy; secondary targets inherit C. Regional action = Σ occupancy × z-scored
target density (PET map or AHBA gene proxy) across 68 Desikan-Killiany regions."""

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

AQUI = Path(__file__).parent
sys.path.insert(0, str(AQUI.parent / "comun"))
import analisis as A  # noqa: E402

FIG = AQUI.parent / "04_figuras"; FIG.mkdir(exist_ok=True)
OUT = AQUI / "salidas"; OUT.mkdir(exist_ok=True)
PDSP = A.RAIZ / "datos_proyectos" / "04_farmacologico" / "PDSP_KiDatabase.csv"

# PDSP receptor names → target, and target → density source ("pet:<map>", "est:<map>" or "gene:<symbol>")
OBJETIVOS = {
    "SERT": (["SERT", "5-HT Transporter", "Serotonin Transporter", "Serotonin uptake"], "pet:5HTT"),
    "NET": (["Norepinephrine transporter", "NET"], "pet:NET"),
    "DAT": (["DAT", "Dopamine Transporter"], "pet:DAT"),
    "5-HT1A": (["5-HT1A"], "pet:5HT1A"), "5-HT1B": (["5-HT1B"], "pet:5HT1B"), "5-HT2A": (["5-HT2A"], "pet:5HT2A"),
    "5-HT2C": (["5-HT2C"], "gene:HTR2C"), "5-HT3": (["5-HT3"], "gene:HTR3A"), "5-HT4": (["5-HT4", "5-HT4L"], "pet:5HT4"),
    "5-HT6": (["5-HT6"], "pet:5HT6"), "5-HT7": (["5-HT7"], "gene:HTR7"),
    "D1": (["D1", "DOPAMINE D1"], "pet:D1"), "D2": (["D2", "DOPAMINE D2", "D2L"], "pet:D2"),
    "H1": (["H1", "HISTAMINE H1"], "gene:HRH1"), "H3": (["H3", "HISTAMINE H3"], "pet:H3"),
    "M1": (["Cholinergic, muscarinic M1", "Muscarinic M1"], "pet:M1"), "M3": (["Cholinergic, muscarinic M3"], "gene:CHRM3"),
    "alpha1A": (["adrenergic Alpha1A", "Alpha 1A Adrenergic Receptor"], "gene:ADRA1A"),
    "alpha2A": (["adrenergic Alpha2A", "Alpha 2A Adrenergic Receptor"], "gene:ADRA2A"),
    "a4b2": (["Cholinergic, Nicotinic Alpha4Beta2"], "pet:A4B2"), "NMDA": (["Glutamate-NMDA", "Glutamate-NMDA-MK801"], "pet:NMDA"),
    "MOR": (["MOR"], "pet:MOR"), "KOR": (["KOR"], "est:KOR"), "CB1": (["CB1"], "pet:CB1"), "GABAA": (["GABA A Benzodiazepine", "GABA-A"], "pet:GABAA"),
    "sigma1": (["Sigma-1"], "gene:SIGMAR1"),
}
# drug: (class, primary target, calibration occupancy, source of the calibration value)
FARMACOS = {
    "FLUOXETINE": ("SSRI", "SERT", 0.80, "meyer2004"), "SERTRALINE": ("SSRI", "SERT", 0.80, "meyer2004"),
    "PAROXETINE": ("SSRI", "SERT", 0.80, "meyer2004"), "CITALOPRAM": ("SSRI", "SERT", 0.80, "meyer2004"),
    "ESCITALOPRAM": ("SSRI", "SERT", 0.80, "meyer2004"), "VENLAFAXINE": ("SNRI", "SERT", 0.80, "assumed (SERT ≈ 80% at therapeutic dose)"),
    "DULOXETINE": ("SNRI", "SERT", 0.80, "assumed (SERT ≈ 80% at therapeutic dose)"), "AMITRIPTYLINE": ("TCA", "SERT", 0.80, "assumed"),
    "NORTRIPTYLINE": ("TCA", "NET", 0.80, "assumed"), "CLOMIPRAMINE": ("TCA", "SERT", 0.80, "assumed"),
    "MIRTAZAPINE": ("NaSSA", "H1", 0.80, "assumed (high H1 occupancy at low dose)"), "VORTIOXETINE": ("Multimodal", "SERT", 0.65, "stenkrona2013/areberg2012 (10 mg)"),
    "BUPROPION": ("NDRI", "DAT", 0.25, "assumed (low DAT occupancy)"), "KETAMINE": ("Rapid-acting", "NMDA", 0.50, "assumed"),
    "PSILOCIN": ("Rapid-acting", "5-HT2A", 0.60, "madsen2019"),
}
# Cipriani 2018 network meta-analysis (Lancet, PMID 29477251), response odds ratios vs placebo; verified 2026-10-31 against Figure 3A of the open-access article (PMC5889788)
CIPRIANI_OR = {"AMITRIPTYLINE": 2.13, "MIRTAZAPINE": 1.89, "DULOXETINE": 1.85, "VENLAFAXINE": 1.78, "PAROXETINE": 1.75, "ESCITALOPRAM": 1.68,
               "SERTRALINE": 1.67, "VORTIOXETINE": 1.66, "BUPROPION": 1.58, "FLUOXETINE": 1.52, "CITALOPRAM": 1.52, "CLOMIPRAMINE": 1.49}


def leer_pdsp():
    alias = {n: t for t, (ns, _) in OBJETIVOS.items() for n in ns}
    ki = defaultdict(list)
    for r in csv.DictReader(open(PDSP, encoding="latin-1")):
        nombre = (r[" Ligand Name"] or "").upper().strip()
        base = next((d for d in FARMACOS if nombre in (d, f"(S)-{d}", f"S-{d}", f"{d} HCL", f"{d} HYDROCHLORIDE")), None)
        t = alias.get(r["Name"])
        if not base or not t:
            continue
        bruto = str(r["ki Val"]).strip()
        if bruto.startswith(">") or "ki Note" in r and str(r.get("ki Note", "")).strip().startswith(">"):
            continue  # censored screening values (> x nM) mean no measurable binding: excluded
        try:
            v = float(bruto.replace("<", ""))
        except ValueError:
            continue
        if v >= 10000:
            continue  # at or beyond the screening ceiling: treated as non-binding
        if v > 0:
            ki[(base, t, r["species"].strip().upper() == "HUMAN")].append(v)
    tabla = {}
    for (d, t, humano), vals in ki.items():
        if (d, t) in tabla and tabla[(d, t)]["human"] and not humano:
            continue
        if humano or (d, t) not in tabla:
            tabla[(d, t)] = {"ki_nM": float(np.exp(np.mean(np.log(vals)))), "n": len(vals), "human": humano,
                             "range": (float(min(vals)), float(max(vals)))}
    return tabla


def densidades():
    PET, EST = A.pet(), A.estado()
    genes, M, _, _ = A.ahba()
    out = {}
    for t, (_, fuente) in OBJETIVOS.items():
        tipo, k = fuente.split(":")
        v = PET.get(k) if tipo == "pet" else EST.get(k) if tipo == "est" else (M[:, genes.index(k)] if k in genes else None)
        if v is not None and np.nanstd(v) > 0:
            out[t] = (v - np.nanmean(v)) / np.nanstd(v)
    return out


def main():
    ki = leer_pdsp(); dens = densidades(); perms = A.permutaciones_spin(); E = A.enigma()
    occ = {}
    for d, (clase, prim, o, _) in FARMACOS.items():
        if (d, prim) not in ki:
            print("no primary Ki", d); continue
        C = o * ki[(d, prim)]["ki_nM"] / (1 - o)
        occ[d] = {t: C / (C + ki[(d, t)]["ki_nM"]) for t in OBJETIVOS if (d, t) in ki}
    accion = {d: np.nansum([occ[d][t] * dens[t] for t in occ[d] if t in dens], axis=0) for d in occ}
    farm = list(accion)
    S = np.array([[A.spearman(accion[a], accion[b])[0] for b in farm] for a in farm])
    from scipy.cluster.hierarchy import linkage, fcluster, dendrogram
    from scipy.spatial.distance import squareform
    from sklearn.metrics import adjusted_rand_score
    Z = linkage(squareform(1 - S, checks=False), "average")
    clases = [FARMACOS[d][0] for d in farm]
    k = len(set(clases)); grupos = fcluster(Z, k, "maxclust")
    ari = adjusted_rand_score(clases, grupos)
    rng = np.random.default_rng(5); nul = [adjusted_rand_score(rng.permutation(clases), grupos) for _ in range(10000)]
    p_ari = float((1 + np.sum(np.array(nul) >= ari)) / 10001)
    filas = []
    for d in farm:
        r, p, _ = A.p_spin(E["MDD_GROSOR"], accion[d], perms)
        ra, pa, _ = A.p_spin(E["MDDADOL_GROSOR"], accion[d], perms)
        filas.append({"drug": d.title(), "class": FARMACOS[d][0], "rho_MDD": r, "p_spin": p, "p_smash": A.p_smash(E["MDD_GROSOR"], accion[d]),
                      "rho_adolescent": ra, "p_spin_adolescent": pa, "primary": FARMACOS[d][1], "calibration_occupancy": FARMACOS[d][2],
                      "calibration_source": FARMACOS[d][3]})
    q = A.fdr([f["p_spin"] for f in filas])
    for f, qq in zip(filas, q):
        f["q_spin"] = float(qq)
    # efficacy (exploratory)
    from scipy.stats import spearmanr
    sel = [f for f in filas if f["drug"].upper() in CIPRIANI_OR]
    rho_ef, p_ef = spearmanr([abs(f["rho_MDD"]) for f in sel], [CIPRIANI_OR[f["drug"].upper()] for f in sel])
    boots = []
    for _ in range(5000):
        b = rng.choice(len(sel), len(sel))
        x = [abs(sel[i]["rho_MDD"]) for i in b]; y = [CIPRIANI_OR[sel[i]["drug"].upper()] for i in b]
        if len(set(x)) > 2:
            boots.append(spearmanr(x, y)[0])
    # off-target (side-effect) occupancies
    efectos = [{"drug": d.title(), **{t: round(occ[d].get(t, float("nan")), 3) for t in ("SERT", "NET", "DAT", "H1", "M1", "M3", "alpha1A", "5-HT2A", "5-HT2C", "NMDA")}} for d in farm]
    res = {"ki": {f"{d}|{t}": v for (d, t), v in ki.items()}, "occupancy": occ, "drugs": farm, "similarity": S.tolist(),
           "ari": ari, "p_ari": p_ari, "clusters": dict(zip(farm, map(int, grupos))), "enigma": filas,
           "efficacy": {"rho": float(rho_ef), "p": float(p_ef), "ci": [float(np.nanpercentile(boots, 2.5)), float(np.nanpercentile(boots, 97.5))], "n": len(sel)},
           "side_effect_occupancy": efectos}
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5), gridspec_kw={"width_ratios": [1, 1.3]})
    dendrogram(Z, labels=[d.title() for d in farm], ax=ax[0], orientation="left", color_threshold=Z[-(k - 1), 2])
    ax[0].set_title("Clustering of regional action maps", fontsize=10)
    orden = [farm.index(x.upper()) for x in [t.get_text() for t in ax[0].get_yticklabels()]][::-1]
    im = ax[1].imshow(S[np.ix_(orden, orden)], cmap="RdBu_r", vmin=-1, vmax=1)
    ax[1].set_xticks(range(len(farm))); ax[1].set_xticklabels([farm[i].title() for i in orden], rotation=90, fontsize=7)
    ax[1].set_yticks(range(len(farm))); ax[1].set_yticklabels([farm[i].title() for i in orden], fontsize=7)
    fig.colorbar(im, ax=ax[1], label="Spearman's ρ between action maps"); ax[1].set_title("Similarity of action maps", fontsize=10)
    fig.savefig(FIG / "fig1_clustering.png", dpi=300, bbox_inches="tight"); fig.savefig(FIG / "fig1_clustering.svg", bbox_inches="tight"); plt.close(fig)
    for d in ("ESCITALOPRAM", "AMITRIPTYLINE", "MIRTAZAPINE", "KETAMINE", "PSILOCIN", "VORTIOXETINE"):
        if d in accion:
            v = accion[d]; A.figura_cortex((v - v.mean()) / v.std(), f"{d.title()}: predicted regional action (z)", FIG / f"fig_map_{d.lower()}")
    A.figura_barras([f["drug"] for f in filas], [f["rho_MDD"] for f in filas], [f["q_spin"] < 0.05 for f in filas],
                    "Action maps vs. adult MDD cortical thinning", FIG / "fig2_enigma")
    Ho = np.array([[e[t] for t in ("SERT", "NET", "DAT", "H1", "M1", "M3", "alpha1A", "5-HT2A", "5-HT2C", "NMDA")] for e in efectos], float)
    fig, ax = plt.subplots(figsize=(7, 5))
    im = ax.imshow(Ho, cmap="viridis", vmin=0, vmax=1)
    ax.set_xticks(range(10)); ax.set_xticklabels(["SERT", "NET", "DAT", "H1", "M1", "M3", "α1A", "5-HT2A", "5-HT2C", "NMDA"], rotation=45, fontsize=8)
    ax.set_yticks(range(len(farm))); ax.set_yticklabels([d.title() for d in farm], fontsize=8)
    for i in range(Ho.shape[0]):
        for j in range(Ho.shape[1]):
            if np.isfinite(Ho[i, j]):
                ax.text(j, i, f"{Ho[i, j]:.2f}", ha="center", va="center", fontsize=5.5, color="w" if Ho[i, j] < 0.6 else "k")
    fig.colorbar(im, label="Predicted occupancy"); ax.set_title("Predicted target occupancy at clinical exposure", fontsize=10)
    fig.savefig(FIG / "fig3_occupancy.png", dpi=300, bbox_inches="tight"); fig.savefig(FIG / "fig3_occupancy.svg", bbox_inches="tight"); plt.close(fig)
    (OUT / "04_results.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    with open(OUT / "04_ki_table.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh); w.writerow(["drug", "target", "Ki_nM_geomean", "n_measurements", "human", "min", "max"])
        for (d, t), v in sorted(ki.items()):
            w.writerow([d.title(), t, round(v["ki_nM"], 3), v["n"], v["human"], *v["range"]])
    with open(OUT / "04_enigma_correspondence.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(filas[0])); w.writeheader(); w.writerows(filas)
    print("ARI", ari, p_ari); print(res["efficacy"])
    for f in filas:
        print(f["drug"], round(f["rho_MDD"], 3), f["p_spin"], round(f["q_spin"], 3), round(f["p_smash"], 4))


if __name__ == "__main__":
    main()
