"""Project 04, statistics review: formal test of the methodology reviewer's point that each drug map reproduces one target map.
For each drug: rho with adult MDD of (a) full map, (b) dominant target only, (c) map without the dominant target, each with
p_spin (10,000 rotations of the drug map, as in the original code) and p_SMASH (5,000 variogram surrogates of the MDD map).
Dominant target = target whose z-scored density map correlates most with the drug's action map.
Also: (d) 'random pharmacology' null: occupancies of each drug reassigned at random to the 21 modelled target maps (10,000 draws),
p = proportion of random profiles with rho <= observed (does the drug align more than an arbitrary profile of the same shape?);
(e) density-weighting alternatives (z, rank, min-max, raw values, z with NET and DAT masked);
(f) corrected calibration values (methodology review: mirtazapine H1 85% measured; bupropion DAT 26% measured; nortriptyline NET 60%).
Reuses the functions of est04_incertidumbre.py (same parsing and model)."""

import csv
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
import numpy as np
from scipy.stats import rankdata

OUT = Path(__file__).parent
sys.path.insert(0, str(OUT))
import est04_incertidumbre as M0  # noqa: E402

A = M0.A


def main():
    rng = np.random.default_rng(7)
    perms = A.permutaciones_spin()
    y = A.enigma()["MDD_GROSOR"]
    PET, EST = A.pet(), A.estado()
    genes, Mx, _, _ = A.ahba()
    tabla = M0.leer_pdsp_crudo()
    farm = [d for d in M0.FARMACOS if (d, M0.FARMACOS[d][1]) in tabla]
    logki = {k: float(np.mean(v["vals"])) for k, v in tabla.items()}
    raw = {}
    for t, (_, f) in M0.OBJETIVOS.items():
        tipo, kk = f.split(":")
        v = PET.get(kk) if tipo == "pet" else EST.get(kk) if tipo == "est" else (Mx[:, genes.index(kk)] if kk in genes else None)
        if v is not None and np.nanstd(v) > 0:
            raw[t] = v

    def escala(modo):
        out = {}
        for t, v in raw.items():
            if modo == "z" or modo == "z_mask_NET_DAT":
                w = (v - v.mean()) / v.std()
                if modo == "z_mask_NET_DAT" and t in ("NET", "DAT"):
                    continue
            elif modo == "rank":
                w = (rankdata(v) - 0.5) / len(v)
            elif modo == "minmax":
                w = (v - v.min()) / (v.max() - v.min())
            else:
                w = v
            out[t] = w
        return out

    def occ_de(calib):
        occ = {}
        for d in farm:
            prim = M0.FARMACOS[d][1]
            C = calib[d] * np.exp(logki[(d, prim)]) / (1 - calib[d])
            occ[d] = {t: C / (C + np.exp(logki[(d, t)])) for t in M0.OBJETIVOS if (d, t) in logki}
        return occ

    def mapa(o, D, excl=(), solo=None):
        ts = [t for t in o if t in D and t not in excl and (solo is None or t == solo)]
        return np.sum([o[t] * D[t] for t in ts], axis=0) if ts else np.full(len(y), np.nan)

    from brainsmash.mapgen.base import Base
    sur = Base(y, A.distancias_euclideas(), seed=1)(n=5000)
    Rs = np.apply_along_axis(rankdata, 1, sur); Rs = (Rs - Rs.mean(1, keepdims=True)) / Rs.std(1, keepdims=True)

    def p_smash(x):
        r = M0.corr_rank(y, x); rx = rankdata(x); rx = (rx - rx.mean()) / rx.std()
        nul = Rs @ rx / len(rx)
        return float((1 + np.sum(np.abs(nul) >= abs(r))) / (1 + len(nul)))

    def test(x):
        if not np.all(np.isfinite(x)) or np.std(x) == 0:
            return {"rho": None, "p_spin": None, "p_smash": None}
        r, p, _ = A.p_spin(y, x, perms)
        return {"rho": round(r, 3), "p_spin": round(float(p), 4), "p_smash": round(p_smash(x), 4)}

    calib0 = {d: M0.FARMACOS[d][2] for d in farm}
    occ0 = occ_de(calib0); Dz = escala("z")
    filas = []
    for d in farm:
        full = mapa(occ0[d], Dz)
        cands = [t for t in occ0[d] if t in Dz]
        dom = max(cands, key=lambda t: M0.corr_rank(full, Dz[t]))
        f = {"drug": d.title(), "dominant_target": dom, "corr_drugmap_vs_dominant": round(M0.corr_rank(full, Dz[dom]), 3),
             "n_targets": len(cands)}
        for lab, x in (("full", full), ("dominant_only", mapa(occ0[d], Dz, solo=dom)), ("without_dominant", mapa(occ0[d], Dz, excl=(dom,)))):
            for kk, v in test(x).items():
                f[f"{lab}_{kk}"] = v
        # random-pharmacology null: same occupancy values, reassigned to random target maps (without replacement)
        occs = np.array([occ0[d][t] for t in cands]); tlist = list(Dz)
        ry = rankdata(y); ry = (ry - ry.mean()) / ry.std()
        Zm = np.array([Dz[t] for t in tlist])
        nul = np.empty(10000)
        for i in range(10000):
            idx = rng.choice(len(tlist), len(occs), replace=False)
            x = occs @ Zm[idx]
            rx = rankdata(x); nul[i] = (rx - rx.mean()) / rx.std() @ ry / len(ry)
        f["p_random_pharmacology_rho_le_obs"] = round(float((1 + np.sum(nul <= f["full_rho"])) / 10001), 4)
        filas.append(f)
        print(f, flush=True)
    with open(OUT / "04_decomposicion_dominante.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(filas[0])); w.writeheader(); w.writerows(filas)
    # weighting alternatives and corrected calibration (rho and p_spin for every drug)
    calib_c = dict(calib0); calib_c.update({"MIRTAZAPINE": 0.85, "BUPROPION": 0.26, "NORTRIPTYLINE": 0.60})
    variantes = {}
    for nombre, D, cal in (("z (primary)", Dz, calib0), ("rank density", escala("rank"), calib0), ("min-max", escala("minmax"), calib0),
                           ("raw density (unscaled)", escala("raw"), calib0), ("z, NET and DAT masked", escala("z_mask_NET_DAT"), calib0),
                           ("corrected calibrations", Dz, calib_c)):
        o = occ_de(cal)
        variantes[nombre] = {}
        for d in farm:
            x = mapa(o[d], D)
            if np.all(np.isfinite(x)) and np.std(x) > 0:
                r, p, _ = A.p_spin(y, x, perms); variantes[nombre][d.title()] = {"rho": round(r, 3), "p_spin": round(float(p), 4)}
            else:
                variantes[nombre][d.title()] = {"rho": None, "p_spin": None}
        ps = [v["p_spin"] for v in variantes[nombre].values() if v["p_spin"] is not None]
        q = A.fdr(ps); j = 0
        for v in variantes[nombre].values():
            if v["p_spin"] is not None:
                v["q_spin"] = round(float(q[j]), 4); j += 1
        print(nombre, {k: (v["rho"], v.get("q_spin")) for k, v in variantes[nombre].items()}, flush=True)
    occc = occ_de(calib_c)
    extra = {"corrected_calibration_occupancies": {d: {t: round(occc[d][t], 3) for t in ("SERT", "NET", "DAT", "H1", "M1", "5-HT2A") if t in occc[d]}
                                                    for d in ("MIRTAZAPINE", "BUPROPION", "NORTRIPTYLINE")}}
    with open(OUT / "04_variantes_ponderacion.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh); w.writerow(["variant", "drug", "rho", "p_spin", "q_spin"])
        for n, dd in variantes.items():
            for d, v in dd.items():
                w.writerow([n, d, v["rho"], v["p_spin"], v.get("q_spin")])
    (OUT / "04_decomposicion_resultados.json").write_text(json.dumps({"decomposition": filas, "weighting_variants": variantes, **extra}, indent=1), encoding="utf-8")
    print(json.dumps(extra, indent=1))


if __name__ == "__main__":
    main()
