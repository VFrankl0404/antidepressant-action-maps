"""Project 04 — H3 after peer review: predicted H1-receptor occupancy versus weight change across drugs.
Weight change (kg, mean difference versus placebo, network meta-analysis) was read from the league table of the supplementary appendix
of Pillinger et al. 2025 (Lancet; CC BY; datos_proyectos/04_farmacologico/mmc1.pdf, p. 70; parsed values in salidas/pillinger_weight.json).
Sedation is not an outcome of that meta-analysis, so H3 is tested for weight only. Drugs without an H1 Ki are excluded."""

import json
import re
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

AQUI = Path(__file__).parent
R = json.loads((AQUI / "salidas" / "04_results.json").read_text(encoding="utf-8"))
PDF = AQUI.parents[1] / "datos_proyectos" / "04_farmacologico" / "mmc1.pdf"
NOMBRES = ["agomelatine", "amitriptylin e", "buproprion", "citalopram", "clomipramin e", "desipramine", "desvenlafaxi ne", "duloxetine",
           "escitalopra m", "fluoxetine", "fluvoxamine", "imipramine", "levomilnacip ran", "maprotiline", "mianserin", "milnacipran",
           "mirtazapine", "moclobemid e", "nortriptyline", "paroxetine", "phenelzine", "placebo", "reboxetine", "sertraline", "trazodone",
           "venlafaxine", "vilazodone", "vortioxetine"]


def peso_vs_placebo():
    """League table (p. 70): row r holds the cells left of the diagonal and is printed after the name of drug r − 1; a positive value
    means that the column treatment increases weight relative to the row treatment."""
    import logging
    import pypdf
    logging.disable(50)
    t = re.sub(r"\s+", " ", pypdf.PdfReader(PDF).pages[69].extract_text().split("League table")[0])
    pos, i = [], 0
    for d in NOMBRES:
        j = t.find(d, i); pos.append(j); i = j + len(d)
    pat = re.compile(r"(-?\d+\.\d+) ?\( ?(-?\d+\.\d+) ?to ?(-?\d+\.\d+)\)")
    seg = [[tuple(map(float, m)) for m in pat.findall(t[pos[k] + len(NOMBRES[k]): pos[k + 1] if k + 1 < len(NOMBRES) else len(t)])]
           for k in range(len(NOMBRES))]
    nom = [d.replace(" ", "") for d in NOMBRES]
    fila = {nom[r]: seg[r - 1] for r in range(1, len(nom))}
    assert all(len(fila[nom[r]]) == r for r in range(1, len(nom)))
    ip = nom.index("placebo"); out = {}
    for c, n in enumerate(nom[:ip]):
        out[n] = fila["placebo"][c]
    for n in nom[ip + 1:]:
        v = fila[n][ip]; out[n] = (-v[0], -v[2], -v[1])
    return {("bupropion" if k == "buproprion" else k): v for k, v in out.items()}


def main():
    W = peso_vs_placebo()
    (AQUI / "salidas" / "pillinger_weight.json").write_text(json.dumps(W, indent=1), encoding="utf-8")
    occ = R["occupancy"]
    filas = [(d.lower(), occ[d]["H1"], W[d.lower()][0]) for d in occ if "H1" in occ[d] and d.lower() in W]
    x = np.array([f[1] for f in filas]); y = np.array([f[2] for f in filas])
    rho, p = spearmanr(x, y)
    rng = np.random.default_rng(4); b = []
    for _ in range(10000):
        i = rng.choice(len(x), len(x))
        if len(set(x[i])) > 2:
            b.append(spearmanr(x[i], y[i])[0])
    sin_mirt = [f for f in filas if f[0] != "mirtazapine"]
    res = {"n": len(filas), "rho": float(rho), "p": float(p), "ci": [float(np.nanpercentile(b, 2.5)), float(np.nanpercentile(b, 97.5))],
           "rho_without_mirtazapine": float(spearmanr([f[1] for f in sin_mirt], [f[2] for f in sin_mirt])[0]),
           "drugs": [{"drug": f[0], "h1_occupancy": f[1], "weight_kg": f[2], "weight_ci": W[f[0]][1:]} for f in filas],
           "excluded_no_h1_ki": [d.lower() for d in occ if "H1" not in occ[d]], "not_in_nma": [d.lower() for d in occ if d.lower() not in W]}
    (AQUI / "salidas" / "04_h3.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
