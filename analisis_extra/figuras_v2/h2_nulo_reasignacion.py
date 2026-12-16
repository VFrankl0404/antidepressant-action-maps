"""Article 04: stores the random-reassignment null (occupancies of each drug reassigned at random to the 21 target maps,
10,000 draws, rng seed 7, same order as est04_decomposicion.py) so that Fig. 3 can show the null band, not only its p value.
Reproduces p_random_pharmacology_rho_le_obs of 04_decomposicion_dominante.csv. No spin/variogram tests are re-run."""
import os, sys, json, csv
from pathlib import Path
os.environ.setdefault("OMP_NUM_THREADS", "2")
import numpy as np
from scipy.stats import rankdata
HERE = Path(__file__).resolve().parent
CODE = HERE.parent / "codigo_original_copia" / "04_codigo"
sys.path.insert(0, str(CODE)); sys.path.insert(0, str(HERE.parent / "codigo_original_copia" / "comun"))
import est04_incertidumbre as M0
A = M0.A
OUT = HERE.parent / "salidas"; OUT.mkdir(exist_ok=True)

rng = np.random.default_rng(7)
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
Dz = {t: (v - v.mean()) / v.std() for t, v in raw.items()}
def occ_de(d):
    prim = M0.FARMACOS[d][1]; cal = M0.FARMACOS[d][2]
    C = cal * np.exp(logki[(d, prim)]) / (1 - cal)
    return {t: C / (C + np.exp(logki[(d, t)])) for t in M0.OBJETIVOS if (d, t) in logki}
ry = rankdata(y); ry = (ry - ry.mean()) / ry.std()
tlist = list(Dz); Zm = np.array([Dz[t] for t in tlist])
rows = []; ref = {r["drug"].upper(): r for r in csv.DictReader(open(CODE / "04_decomposicion_dominante.csv", encoding="utf-8-sig"))}
for d in farm:
    o = occ_de(d); cands = [t for t in o if t in Dz]
    full = np.sum([o[t] * Dz[t] for t in cands], axis=0)
    rx = rankdata(full); obs = float((rx - rx.mean()) / rx.std() @ ry / len(ry))
    occs = np.array([o[t] for t in cands]); nul = np.empty(10000)
    for i in range(10000):
        idx = rng.choice(len(tlist), len(occs), replace=False)
        x = occs @ Zm[idx]; rx = rankdata(x); nul[i] = (rx - rx.mean()) / rx.std() @ ry / len(ry)
    p = float((1 + np.sum(nul <= obs)) / 10001)
    r = dict(drug=d.title(), rho_obs=round(obs, 3), null_2_5=round(float(np.percentile(nul, 2.5)), 3), null_50=round(float(np.percentile(nul, 50)), 3),
             null_97_5=round(float(np.percentile(nul, 97.5)), 3), p_random_le_obs=round(p, 4), p_stored=float(ref[d]["p_random_pharmacology_rho_le_obs"]))
    rows.append(r); print(r, flush=True)
with open(OUT / "h2_nulo_reasignacion.csv", "w", newline="", encoding="utf-8-sig") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
