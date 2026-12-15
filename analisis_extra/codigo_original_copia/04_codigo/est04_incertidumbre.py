"""Project 04, statistics review (17-Nov-2026). Self-contained re-implementation of the primary model of analisis_04.py
(same PDSP parsing, targets, calibrations, density maps, spin permutations), used to:
 (0) reproduce the primary numbers (rho, p_spin, ARI) from scratch;
 (1) FDR on the variogram (SMASH) p values and across adult+adolescent maps; effective number of independent tests;
 (2) BrainSMASH surrogates of each ACTION map (the manuscript says 'preserves the spatial autocorrelation of each map',
     but the original code generates surrogates of the ENIGMA map only);
 (3) Monte Carlo propagation of uncertainty in Ki (log-normal, between-measurement spread), calibration occupancy
     (uniform over plausible ranges), AHBA donor resampling (gene-proxy targets) and ENIGMA effect-size SE (from d and p);
 (4) consensus (co-clustering) of the drug clustering across Monte Carlo draws and across k;
 (5) small-n inference for efficacy (n=11) and H3 weight (n=10): permutation p, Bonett-Wright CI, Kendall tau Bayes factor,
     and the same correlations recomputed inside every Monte Carlo draw.
Writes only to this folder."""
import os as _os  # repository configuration: DATA_DIR = folder with the downloaded inputs (see README, "Configuration")
DATA_DIR = _os.environ.get("DATA_DIR", _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "../../..", "data_external")))
REPO_DIR = _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "../../.."))

import csv
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from scipy.stats import kendalltau, norm, rankdata, spearmanr
from sklearn.metrics import adjusted_rand_score

OUT = Path(__file__).parent
sys.path.insert(0, _os.path.join(REPO_DIR, "analisis_extra/codigo_original_copia/comun"))
import analisis as A  # noqa: E402

PDSP = A.RAIZ / "datos_proyectos" / "04_farmacologico" / "PDSP_KiDatabase.csv"
H3J = Path(_os.path.join(DATA_DIR, "manuscritos/ARTICULOS/04 - Atlas farmacológico de los antidepresivos/2_PROYECTO/codigo_y_datos/salidas/04_h3.json"))

# copied verbatim from analisis_04.py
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
FARMACOS = {
    "FLUOXETINE": ("SSRI", "SERT", 0.80, "meyer2004"), "SERTRALINE": ("SSRI", "SERT", 0.80, "meyer2004"),
    "PAROXETINE": ("SSRI", "SERT", 0.80, "meyer2004"), "CITALOPRAM": ("SSRI", "SERT", 0.80, "meyer2004"),
    "ESCITALOPRAM": ("SSRI", "SERT", 0.80, "meyer2004"), "VENLAFAXINE": ("SNRI", "SERT", 0.80, "assumed"),
    "DULOXETINE": ("SNRI", "SERT", 0.80, "assumed"), "AMITRIPTYLINE": ("TCA", "SERT", 0.80, "assumed"),
    "NORTRIPTYLINE": ("TCA", "NET", 0.80, "assumed"), "CLOMIPRAMINE": ("TCA", "SERT", 0.80, "assumed"),
    "MIRTAZAPINE": ("NaSSA", "H1", 0.80, "assumed"), "VORTIOXETINE": ("Multimodal", "SERT", 0.65, "x"),
    "BUPROPION": ("NDRI", "DAT", 0.25, "assumed"), "KETAMINE": ("Rapid-acting", "NMDA", 0.50, "assumed"),
    "PSILOCIN": ("Rapid-acting", "5-HT2A", 0.60, "madsen2019"),
}
CIPRIANI_OR = {"AMITRIPTYLINE": 2.13, "MIRTAZAPINE": 1.89, "DULOXETINE": 1.85, "VENLAFAXINE": 1.78, "PAROXETINE": 1.75, "ESCITALOPRAM": 1.68,
               "SERTRALINE": 1.67, "VORTIOXETINE": 1.66, "BUPROPION": 1.58, "FLUOXETINE": 1.52, "CITALOPRAM": 1.52, "CLOMIPRAMINE": 1.49}
# plausible calibration ranges for the Monte Carlo (uniform)
RANGO = {"SSRI": (0.70, 0.90), "SNRI": (0.60, 0.90), "TCA": (0.60, 0.90), "MIRTAZAPINE": (0.50, 0.95), "BUPROPION": (0.10, 0.40),
         "KETAMINE": (0.30, 0.80), "PSILOCIN": (0.40, 0.75)}


def leer_pdsp_crudo():
    """Same rules as analisis_04.leer_pdsp, but keeps the raw values of the set that is used (human if any, else other species)."""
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
            continue
        try:
            v = float(bruto.replace("<", ""))
        except ValueError:
            continue
        if v >= 10000:
            continue
        if v > 0:
            ki[(base, t, r["species"].strip().upper() == "HUMAN")].append(v)
    tabla = {}
    for (d, t, humano), vals in ki.items():
        if (d, t) in tabla and tabla[(d, t)]["human"] and not humano:
            continue
        if humano or (d, t) not in tabla:
            tabla[(d, t)] = {"vals": np.log(vals), "human": humano}
    return tabla


def rk(x):
    return rankdata(x)


def corr_rank(a, b):
    return float(np.corrcoef(rk(a), rk(b))[0, 1])


def main():
    rng = np.random.default_rng(20261117)
    perms = A.permutaciones_spin()
    E = A.enigma(); y = E["MDD_GROSOR"]; ya = E["MDDADOL_GROSOR"]
    PET, EST = A.pet(), A.estado()
    genes, M, Dn, _ = A.ahba()
    tabla = leer_pdsp_crudo()
    farm = [d for d in FARMACOS if (d, FARMACOS[d][1]) in tabla]
    clases = [FARMACOS[d][0] for d in farm]
    k = len(set(clases))
    crudo = {}
    for t, (_, f) in OBJETIVOS.items():
        tipo, kk = f.split(":")
        crudo[t] = (tipo, PET.get(kk) if tipo == "pet" else EST.get(kk) if tipo == "est" else (kk if kk in genes else None))

    def dens(donantes=None):
        out = {}
        for t, (tipo, v) in crudo.items():
            if v is None:
                continue
            if tipo == "gene":
                j = genes.index(v)
                v = M[:, j] if donantes is None else Dn[donantes, :, j].mean(0)
            if np.nanstd(v) > 0:
                out[t] = (v - np.nanmean(v)) / np.nanstd(v)
        return out

    def modelo(logki, calib, D):
        acc, occ = {}, {}
        for d in farm:
            prim = FARMACOS[d][1]; o = calib[d]
            C = o * np.exp(logki[(d, prim)]) / (1 - o)
            occ[d] = {t: C / (C + np.exp(logki[(d, t)])) for t in OBJETIVOS if (d, t) in logki}
            acc[d] = np.nansum([occ[d][t] * D[t] for t in occ[d] if t in D], axis=0)
        return acc, occ

    def cluster(acc):
        S = np.array([[corr_rank(acc[a], acc[b]) for b in farm] for a in farm])
        Z = linkage(squareform(1 - S, checks=False), "average")
        return S, Z

    # ---------------- (0) reproduction
    logki0 = {key: float(np.mean(v["vals"])) for key, v in tabla.items()}
    calib0 = {d: FARMACOS[d][2] for d in farm}
    D0 = dens()
    acc0, occ0 = modelo(logki0, calib0, D0)
    S0, Z0 = cluster(acc0)
    g0 = fcluster(Z0, k, "maxclust")
    repro = {"ari": adjusted_rand_score(clases, g0), "drugs": {}}
    for d in farm:
        r, p, _ = A.p_spin(y, acc0[d], perms)
        repro["drugs"][d] = {"rho": r, "p_spin": float(p)}
    # ---------------- (1) multiplicity and effective number of tests
    orig = {f["drug"].upper(): f for f in json.loads((H3J.parent / "04_results.json").read_text(encoding="utf-8"))["enigma"]}
    ps = np.array([orig[d]["p_spin"] for d in farm]); psm = np.array([orig[d]["p_smash"] for d in farm])
    pad = np.array([orig[d]["p_spin_adolescent"] for d in farm])
    q_smash = A.fdr(psm); q28 = A.fdr(np.concatenate([ps, pad]))[:len(farm)]
    both = np.maximum(ps, psm); q_both = A.fdr(both)
    ev = np.linalg.eigvalsh(S0)
    meff_nyholt = 1 + (len(farm) - 1) * (1 - np.var(ev, ddof=1) / len(farm))
    meff_liji = float(np.sum((ev >= 1).astype(float) + (ev - np.floor(np.clip(ev, 0, None)))))
    mult = {d: {"p_spin": float(a), "q_spin": float(qq), "p_smash": float(b), "q_smash": float(c), "q_spin_adult+adolescent_28": float(e),
                "p_max(spin,smash)": float(m), "q_max": float(qm)}
            for d, a, qq, b, c, e, m, qm in zip(farm, ps, A.fdr(ps), psm, q_smash, q28, both, q_both)}
    # ---------------- (2) SMASH surrogates of each action map
    from brainsmash.mapgen.base import Base
    Deu = A.distancias_euclideas()
    smash_drug = {}
    for d in farm:
        sur = Base(acc0[d], Deu, seed=11)(n=5000)
        r0 = corr_rank(y, acc0[d])
        ry = rk(y); ry = (ry - ry.mean()) / ry.std()
        R = np.apply_along_axis(rk, 1, sur); R = (R - R.mean(1, keepdims=True)) / R.std(1, keepdims=True)
        nul = R @ ry / len(ry)
        smash_drug[d] = float((1 + np.sum(np.abs(nul) >= abs(r0))) / (1 + len(nul)))
    q_smash_drug = A.fdr([smash_drug[d] for d in farm])
    # ---------------- (3)+(4)+(5) Monte Carlo
    sd_pairs = [np.std(v["vals"], ddof=1) for v in tabla.values() if len(v["vals"]) >= 3]
    sd_def = float(np.median(sd_pairs))
    sd = {key: (float(np.std(v["vals"], ddof=1)) if len(v["vals"]) >= 3 else sd_def) for key, v in tabla.items()}
    sd = {key: max(s, sd_def / 2) for key, s in sd.items()}  # floor: no pair is assumed more precise than half the typical spread
    # ENIGMA SE from d and two-sided p (clip p to avoid infinite/zero z); fallback median SE
    tE = A.tabla(A.ATLAS / "enigma_by_structure.csv")
    pE = A.vector(tE["MDD_THICKNESS_p"])
    z = norm.isf(np.clip(pE, 1e-12, 0.999) / 2)
    se = np.abs(y) / z
    ok = (pE < 0.5) & np.isfinite(se)
    se_med = float(np.median(se[ok])); se = np.where(ok, se, se_med)
    NMC = 1000; NPERM = 1000
    pidx = perms[:NPERM]
    W = {x["drug"].upper(): (x["weight_kg"], x["weight_ci"]) for x in json.loads(H3J.read_text(encoding="utf-8"))["drugs"]}
    h3d = [d for d in farm if d in W]
    efd = [d for d in farm if d in CIPRIANI_OR]
    res_mc = {d: {"rho": [], "sig_spin": [], "sig_q": []} for d in farm}
    co = np.zeros((len(farm), len(farm))); aris = []; co_k = {kk: np.zeros((len(farm), len(farm))) for kk in (4, 5, 7, 8)}
    rho_ef, rho_h3, rho_h3_ki_only = [], [], []
    for it in range(NMC):
        logki = {key: rng.normal(logki0[key], sd[key]) for key in logki0}
        calib = {}
        for d in farm:
            c = FARMACOS[d][0]
            lo, hi = RANGO.get(d, RANGO.get(c, (0.6, 0.9)))
            calib[d] = rng.uniform(lo, hi)
        D = dens(rng.integers(0, Dn.shape[0], Dn.shape[0]))
        yy = y + rng.normal(0, se)
        acc, occ = modelo(logki, calib, D)
        ry = rk(yy); ry = (ry - ry.mean()) / ry.std()
        pv = []
        for d in farm:
            ra = rk(acc[d]); ra = (ra - ra.mean()) / ra.std()
            r = float(ra @ ry / len(ry))
            nul = ra[pidx] @ ry / len(ry)
            p = (1 + np.sum(np.abs(nul) >= abs(r))) / (1 + NPERM)
            res_mc[d]["rho"].append(r); res_mc[d]["sig_spin"].append(p < 0.05); pv.append(p)
        qv = A.fdr(pv)
        for d, qq in zip(farm, qv):
            res_mc[d]["sig_q"].append(qq < 0.05)
        S, Z = cluster(acc)
        g = fcluster(Z, k, "maxclust")
        co += (g[:, None] == g[None, :]); aris.append(adjusted_rand_score(clases, g))
        for kk in co_k:
            gk = fcluster(Z, kk, "maxclust"); co_k[kk] += (gk[:, None] == gk[None, :])
        rho_ef.append(spearmanr([-res_mc[d]["rho"][-1] for d in efd], [CIPRIANI_OR[d] for d in efd])[0])
        wdraw = [rng.normal(W[d][0], (W[d][1][1] - W[d][1][0]) / 3.92) for d in h3d]
        rho_h3.append(spearmanr([occ[d]["H1"] for d in h3d], wdraw)[0])
        rho_h3_ki_only.append(spearmanr([occ[d]["H1"] for d in h3d], [W[d][0] for d in h3d])[0])
        if it % 100 == 0:
            print("MC", it, flush=True)
    co /= NMC
    mc_tab = []
    for d in farm:
        r = np.array(res_mc[d]["rho"])
        mc_tab.append({"drug": d.title(), "rho_primary": round(corr_rank(y, acc0[d]), 3), "rho_mc_median": round(float(np.median(r)), 3),
                       "rho_mc_2.5": round(float(np.percentile(r, 2.5)), 3), "rho_mc_97.5": round(float(np.percentile(r, 97.5)), 3),
                       "prop_rho_neg": round(float(np.mean(r < 0)), 3), "prop_p_spin_lt_0.05": round(float(np.mean(res_mc[d]["sig_spin"])), 3),
                       "prop_q_spin_lt_0.05": round(float(np.mean(res_mc[d]["sig_q"])), 3)})
    with open(OUT / "04_montecarlo_alignment.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(mc_tab[0])); w.writeheader(); w.writerows(mc_tab)
    with open(OUT / "04_coclustering_k6.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh); w.writerow([""] + [d.title() for d in farm])
        for d, row in zip(farm, co):
            w.writerow([d.title()] + [round(float(x), 3) for x in row])
    i = {d: n for n, d in enumerate(farm)}
    ssri = [i[d] for d in farm if FARMACOS[d][0] == "SSRI"]
    sertc = [i[d] for d in ("FLUOXETINE", "SERTRALINE", "PAROXETINE", "CITALOPRAM", "ESCITALOPRAM", "VENLAFAXINE", "DULOXETINE", "CLOMIPRAMINE")]
    cons = {"p_ami_mirt_k6": float(co[i["AMITRIPTYLINE"], i["MIRTAZAPINE"]]),
            "p_ami_mirt_by_k": {kk: float(v[i["AMITRIPTYLINE"], i["MIRTAZAPINE"]] / NMC) for kk, v in co_k.items()},
            "min_pairwise_coassign_SSRIs": float(co[np.ix_(ssri, ssri)].min()),
            "min_pairwise_coassign_SERT_cluster(8 drugs)": float(co[np.ix_(sertc, sertc)].min()),
            "ari_mc_median": float(np.median(aris)), "ari_mc_2.5_97.5": [float(np.percentile(aris, 2.5)), float(np.percentile(aris, 97.5))],
            "primary_ari": float(repro["ari"])}
    # k sensitivity on the primary maps
    ksens = {}
    for kk in range(3, 10):
        g = fcluster(Z0, kk, "maxclust")
        ksens[kk] = {"ari": float(adjusted_rand_score(clases, g)), "ami_with_mirt": bool(g[i["AMITRIPTYLINE"]] == g[i["MIRTAZAPINE"]])}

    # ---------------- (5) small-n inference
    def small_n(x, yv, nperm=100000):
        x = np.asarray(x, float); yv = np.asarray(yv, float); n = len(x)
        rho = spearmanr(x, yv)[0]
        rx = rk(x)
        nul = np.array([spearmanr(rx, rng.permutation(yv))[0] for _ in range(nperm)])
        p_perm = float((1 + np.sum(np.abs(nul) >= abs(rho) - 1e-12)) / (1 + nperm))
        se_bw = np.sqrt((1 + rho ** 2 / 2) / (n - 3))
        ci = np.tanh(np.arctanh(rho) + np.array([-1, 1]) * 1.96 * se_bw)
        tau = kendalltau(x, yv)[0]
        # Bayes factor for Kendall's tau (van Doorn, Ly, Marsman, Wagenmakers 2018): T* ~ N(1.5*tau*sqrt(n), 1),
        # T* = 3*S / sqrt(n(n-1)(2n+5)/2), uniform prior on tau in (-1, 1)
        S = tau * n * (n - 1) / 2
        T = 3 * S / np.sqrt(n * (n - 1) * (2 * n + 5) / 2)
        grid = np.linspace(-1, 1, 20001)
        bf10 = float(np.trapezoid(norm.pdf(T, 1.5 * grid * np.sqrt(n), 1) * 0.5, grid) / norm.pdf(T, 0, 1))
        gp = grid[grid > 0]
        bfplus = float(np.trapezoid(norm.pdf(T, 1.5 * gp * np.sqrt(n), 1) * 1.0, gp) / norm.pdf(T, 0, 1))
        loo = [spearmanr(np.delete(x, j), np.delete(yv, j))[0] for j in range(n)]
        return {"n": n, "rho": float(rho), "p_perm_two_sided": p_perm, "ci95_bonett_wright": [float(ci[0]), float(ci[1])],
                "kendall_tau": float(tau), "BF10_kendall_two_sided": bf10, "BF+0_kendall_one_sided": bfplus,
                "leave_one_out_range": [float(min(loo)), float(max(loo))]}
    ef = small_n([-corr_rank(y, acc0[d]) for d in efd], [CIPRIANI_OR[d] for d in efd])
    h3 = small_n([occ0[d]["H1"] for d in h3d], [W[d][0] for d in h3d])
    h3_nomirt = small_n([occ0[d]["H1"] for d in h3d if d != "MIRTAZAPINE"], [W[d][0] for d in h3d if d != "MIRTAZAPINE"])
    ef["mc_rho_median_2.5_97.5"] = [float(np.median(rho_ef)), float(np.percentile(rho_ef, 2.5)), float(np.percentile(rho_ef, 97.5))]
    h3["mc_rho_ki_calib_ahba_and_weight_se_median_2.5_97.5"] = [float(np.nanmedian(rho_h3)), float(np.nanpercentile(rho_h3, 2.5)), float(np.nanpercentile(rho_h3, 97.5))]
    h3["mc_rho_ki_calib_only_median_2.5_97.5"] = [float(np.nanmedian(rho_h3_ki_only)), float(np.nanpercentile(rho_h3_ki_only, 2.5)), float(np.nanpercentile(rho_h3_ki_only, 97.5))]
    out = {"reproduction": repro, "multiplicity": mult, "effective_tests": {"nyholt": float(meff_nyholt), "li_ji": meff_liji, "eigenvalues": ev.tolist()},
           "smash_surrogates_of_action_maps_p": smash_drug, "smash_action_maps_q": dict(zip(farm, map(float, q_smash_drug))),
           "montecarlo": {"n_draws": NMC, "n_spin_per_draw": NPERM, "ki_logsd_default_ln": sd_def, "n_pairs_with_3plus": len(sd_pairs),
                          "calibration_ranges": RANGO, "enigma_se_median": se_med, "alignment": mc_tab, "consensus": cons},
           "k_sensitivity_primary": ksens, "efficacy_n11": ef, "h3_weight_n10": h3, "h3_without_mirtazapine": h3_nomirt}
    (OUT / "04_estadistica_resultados.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    print(json.dumps({kx: out[kx] for kx in ("reproduction", "effective_tests", "smash_surrogates_of_action_maps_p", "efficacy_n11", "h3_weight_n10", "h3_without_mirtazapine", "k_sensitivity_primary")}, indent=1, default=float))
    print(json.dumps(out["montecarlo"]["consensus"], indent=1)); print(json.dumps(mult, indent=1))
    for r in mc_tab:
        print(r)


if __name__ == "__main__":
    main()
