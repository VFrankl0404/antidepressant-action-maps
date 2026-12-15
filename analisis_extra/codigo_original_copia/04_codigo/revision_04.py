"""Project 04 — analyses added after peer review.
(1) Vortioxetine added with literature Ki values for human recombinant targets (Bang-Andersen et al. 2011, J Med Chem 54:3206; PMID
    21486038: SERT 1.6, 5-HT1A 15, 5-HT1B 33, 5-HT3 3.7, 5-HT7 19 nM) and a SERT calibration occupancy of 54% at 10 mg, derived from the
    reported oral KD dose of 8.5 mg (Stenkrona et al. 2013; one-site model, 10 / (10 + 8.5)).
(2) Sensitivity analyses: PET targets only; median instead of geometric-mean Ki; human Ki only; min–max instead of z scaling of target
    densities; assumed calibration occupancies set low (transporters 50%, receptors 30%) or high (90% / 80%); leave-one-target-out for
    the drugs aligned with the MDD map.
(3) H4: mean percentile of eight medial prefrontal and cingulate regions in each drug map, against 10,000 rotations of the map."""

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.metrics import adjusted_rand_score

AQUI = Path(__file__).parent
sys.path.insert(0, str(AQUI.parent / "comun"))
import analisis as A  # noqa: E402
from analisis_04 import FARMACOS, OBJETIVOS, PDSP  # noqa: E402

VORTIOXETINA = {"SERT": 1.6, "5-HT1A": 15.0, "5-HT1B": 33.0, "5-HT3": 3.7, "5-HT7": 19.0}
FARM = dict(FARMACOS); FARM["VORTIOXETINE"] = ("Multimodal", "SERT", 10 / (10 + 8.5), "stenkrona2013 (KD dose 8.5 mg; 10 mg)")
MEDIAL = [f"{n}_{l}" for l in ("L", "R") for n in ("medialorbitofrontal", "rostralanteriorcingulate", "caudalanteriorcingulate", "posteriorcingulate")]
ALINEADOS = ["AMITRIPTYLINE", "MIRTAZAPINE", "BUPROPION", "PSILOCIN"]


def leer(agregado="geo", solo_humano=False):
    alias = {n: t for t, (ns, _) in OBJETIVOS.items() for n in ns}
    ki = defaultdict(list)
    for r in csv.DictReader(open(PDSP, encoding="latin-1")):
        nombre = (r[" Ligand Name"] or "").upper().strip()
        base = next((d for d in FARM if nombre in (d, f"(S)-{d}", f"S-{d}", f"{d} HCL", f"{d} HYDROCHLORIDE")), None)
        t = alias.get(r["Name"])
        if not base or not t:
            continue
        bruto = str(r["ki Val"]).strip()
        if bruto.startswith(">"):
            continue
        try:
            v = float(bruto.replace("<", ""))
        except ValueError:
            continue
        if 0 < v < 10000:
            ki[(base, t, r["species"].strip().upper() == "HUMAN")].append(v)
    tabla = {}
    for (d, t, humano), vals in ki.items():
        if solo_humano and not humano:
            continue
        if (d, t) in tabla and tabla[(d, t)][1] and not humano:
            continue
        if humano or (d, t) not in tabla:
            tabla[(d, t)] = (float(np.exp(np.mean(np.log(vals))) if agregado == "geo" else np.median(vals)), humano)
    out = {k: v[0] for k, v in tabla.items()}
    for t, v in VORTIOXETINA.items():
        out[("VORTIOXETINE", t)] = v
    return out


def densidades(escala="z", solo_pet=False):
    PET, EST = A.pet(), A.estado()
    genes, M, _, _ = A.ahba()
    out = {}
    for t, (_, fuente) in OBJETIVOS.items():
        tipo, k = fuente.split(":")
        if solo_pet and tipo == "gene":
            continue
        v = PET.get(k) if tipo == "pet" else EST.get(k) if tipo == "est" else (M[:, genes.index(k)] if k in genes else None)
        if v is not None and np.nanstd(v) > 0:
            out[t] = (v - np.nanmean(v)) / np.nanstd(v) if escala == "z" else (v - np.nanmin(v)) / (np.nanmax(v) - np.nanmin(v))
    return out


def modelo(ki, dens, calib=None, excluir=None):
    acc = {}
    for d, (clase, prim, o, fuente) in FARM.items():
        if (d, prim) not in ki:
            continue
        if calib and "assumed" in fuente:
            o = calib[0] if prim in ("SERT", "NET", "DAT") else calib[1]
        C = o * ki[(d, prim)] / (1 - o)
        occ = {t: C / (C + ki[(d, t)]) for t in OBJETIVOS if (d, t) in ki and t != excluir}
        acc[d] = np.nansum([occ[t] * dens[t] for t in occ if t in dens], axis=0)
    return acc


def resumen(acc, y, perms, con_p=True):
    farm = list(acc)
    S = np.array([[A.spearman(acc[a], acc[b])[0] for b in farm] for a in farm])
    clases = [FARM[d][0] for d in farm]
    grupos = fcluster(linkage(squareform(1 - S, checks=False), "average"), len(set(clases)), "maxclust")
    filas = {}
    for d in farm:
        if con_p:
            r, p, _ = A.p_spin(y, acc[d], perms)
        else:
            r, p = A.spearman(y, acc[d])[0], np.nan
        filas[d] = {"rho": float(r), "p_spin": float(p)}
    return {"ari": float(adjusted_rand_score(clases, grupos)), "clusters": dict(zip(farm, map(int, grupos))), "drugs": filas,
            "mixed_class_cluster": any(len({FARM[d][0] for d, g in zip(farm, grupos) if g == k}) > 1 for k in set(grupos))}


def main():
    perms = A.permutaciones_spin(); y = A.enigma()["MDD_GROSOR"]
    ki = leer(); dens = densidades()
    out = {"variants": {}}
    base = modelo(ki, dens)
    out["variants"]["primary (with vortioxetine)"] = resumen(base, y, perms)
    out["vortioxetine_p_smash"] = float(A.p_smash(y, base["VORTIOXETINE"]))
    out["variants"]["PET targets only"] = resumen(modelo(ki, densidades(solo_pet=True)), y, perms)
    out["variants"]["median Ki"] = resumen(modelo(leer("median"), dens), y, perms)
    out["variants"]["human Ki only"] = resumen(modelo(leer(solo_humano=True), dens), y, perms)
    out["variants"]["min-max scaling"] = resumen(modelo(ki, densidades("minmax")), y, perms)
    out["variants"]["assumed calibration low"] = resumen(modelo(ki, dens, (0.5, 0.3)), y, perms)
    out["variants"]["assumed calibration high"] = resumen(modelo(ki, dens, (0.9, 0.8)), y, perms)
    loto = {}
    for d in ALINEADOS:
        objetivos = [t for t in OBJETIVOS if (d, t) in ki and t != FARM[d][1]]
        rs = {t: A.spearman(y, modelo(ki, dens, excluir=t)[d])[0] for t in objetivos}
        loto[d] = {"min": min(rs.values()), "max": max(rs.values()), "most_influential": max(rs, key=lambda t: rs[t])}
    out["leave_one_target_out"] = loto
    idx = [A.REGIONES.index(r) for r in MEDIAL]
    h4 = {}
    for d, v in base.items():
        rank = (np.argsort(np.argsort(v)) + 0.5) / len(v)
        obs = float(rank[idx].mean())
        nul = []
        for p in perms:
            w = v[p]; ok = np.isfinite(w)
            rk = np.full(len(w), np.nan); rk[ok] = (np.argsort(np.argsort(w[ok])) + 0.5) / ok.sum()
            nul.append(np.nanmean(rk[idx]))
        nul = np.array(nul); nul = nul[np.isfinite(nul)]
        h4[d] = {"mean_percentile": obs, "p_spin_high": float((1 + np.sum(nul >= obs)) / (1 + len(nul)))}
    out["h4_medial"] = h4
    (AQUI / "salidas" / "04_revision.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    for k, v in out["variants"].items():
        print(k, round(v["ari"], 2), v["mixed_class_cluster"], {d[:5]: round(x["rho"], 2) for d, x in v["drugs"].items() if d in ALINEADOS + ["VORTIOXETINE"]},
              {d[:5]: round(x["p_spin"], 3) for d, x in v["drugs"].items() if d in ALINEADOS})
    print(loto); print({d[:6]: (round(x["mean_percentile"], 2), round(x["p_spin_high"], 3)) for d, x in h4.items()})


if __name__ == "__main__":
    main()
