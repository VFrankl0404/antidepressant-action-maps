"""FINAL_ENVIO 2026-12-15, project 04. Rebuilds the predicted action maps from the saved occupancies (04_results.json) and the
same z-scored density maps as the original analysis, checks that the correlations with the adult ENIGMA MDD map reproduce
Table 1, and exports the 68-region maps (drugs, targets, MDD) used by the 3D figures. Light job (<300 MB, <1 min)."""
import os as _os  # repository configuration: DATA_DIR = folder with the downloaded inputs (see README, "Configuration")
DATA_DIR = _os.environ.get("DATA_DIR", _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "data_external")))
REPO_DIR = _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), ".."))
import csv
import json
import sys
from pathlib import Path

import numpy as np

AQUI = Path(__file__).parent
sys.path.insert(0, str(AQUI / "codigo_original_copia" / "comun"))
sys.path.insert(0, str(AQUI / "codigo_original_copia" / "04_codigo"))
import analisis as A  # noqa: E402
import analisis_04 as M  # noqa: E402

OUT = AQUI / "salidas"; OUT.mkdir(exist_ok=True)
RES = Path(_os.path.join(DATA_DIR, "resultados/04_codigo/salidas/04_results.json"))


def main():
    res = json.loads(RES.read_text(encoding="utf-8"))
    dens = M.densidades()
    E = A.enigma()
    mdd = E["MDD_GROSOR"]
    occ = res["occupancy"]
    accion = {d: np.nansum([occ[d][t] * dens[t] for t in occ[d] if t in dens], axis=0) for d in res["drugs"]}
    check = []
    for f in res["enigma"]:
        d = f["drug"].upper()
        r, _ = A.spearman(mdd, accion[d])
        check.append({"drug": f["drug"], "rho_recomputed": round(r, 4), "rho_table1": round(f["rho_MDD"], 4),
                      "match": abs(r - f["rho_MDD"]) < 1e-6})
    with open(OUT / "extra01_verificacion_rho.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(check[0])); w.writeheader(); w.writerows(check)
    # 68-region export (z-scored action maps, z-scored target maps, MDD d)
    cols = {f"drug_{d.title()}": (accion[d] - accion[d].mean()) / accion[d].std() for d in res["drugs"]}
    cols.update({f"target_{t}": dens[t] for t in sorted(dens)})
    cols["ENIGMA_MDD_adult_d"] = mdd
    with open(OUT / "extra01_mapas_68_regiones.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh); w.writerow(["region"] + list(cols))
        for i, reg in enumerate(A.REGIONES):
            w.writerow([reg] + [f"{cols[c][i]:.5f}" for c in cols])
    # SSRIs without SERT (z-scoring consequence, audit point): rho with MDD
    sin = []
    for d in ("FLUOXETINE", "SERTRALINE", "PAROXETINE", "CITALOPRAM", "ESCITALOPRAM", "VENLAFAXINE", "DULOXETINE", "CLOMIPRAMINE"):
        resto = np.nansum([occ[d][t] * dens[t] for t in occ[d] if t in dens and t != "SERT"], axis=0)
        sin.append({"drug": d.title(), "rho_full": round(A.spearman(mdd, accion[d])[0], 3),
                    "rho_without_SERT": round(A.spearman(mdd, resto)[0], 3), "rho_SERT_alone": round(A.spearman(mdd, dens["SERT"])[0], 3)})
    with open(OUT / "extra01_sin_SERT.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(sin[0])); w.writeheader(); w.writerows(sin)
    print("all rho match Table 1:", all(c["match"] for c in check))
    for s in sin:
        print(s)


if __name__ == "__main__":
    main()
