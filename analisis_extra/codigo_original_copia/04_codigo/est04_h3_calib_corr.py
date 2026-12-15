"""H3 with corrected calibrations (mirtazapine H1 85%, nortriptyline NET 60%): H1 occupancies recomputed, Spearman + permutation p."""
import json, numpy as np
from scipy.stats import spearmanr
import est04_incertidumbre as M0
t = M0.leer_pdsp_crudo(); lk = {k: float(np.mean(v["vals"])) for k, v in t.items()}
H = json.loads(M0.H3J.read_text(encoding="utf-8"))["drugs"]
cal = {d: M0.FARMACOS[d][2] for d in M0.FARMACOS}; cal.update({"MIRTAZAPINE": 0.85, "NORTRIPTYLINE": 0.60, "BUPROPION": 0.26})
def h1(d):
    p = M0.FARMACOS[d][1]; C = cal[d] * np.exp(lk[(d, p)]) / (1 - cal[d]); return C / (C + np.exp(lk[(d, "H1")]))
x = [h1(h["drug"].upper()) for h in H]; y = [h["weight_kg"] for h in H]
r = spearmanr(x, y)[0]; rng = np.random.default_rng(3)
nul = np.array([spearmanr(x, rng.permutation(y))[0] for _ in range(100000)])
out = {"h1_occ": dict(zip([h["drug"] for h in H], map(float, x))), "rho": float(r), "p_perm": float((1 + np.sum(np.abs(nul) >= abs(r) - 1e-12)) / 100001)}
json.dump(out, open("04_h3_calibracion_corregida.json", "w"), indent=1); print(out)
