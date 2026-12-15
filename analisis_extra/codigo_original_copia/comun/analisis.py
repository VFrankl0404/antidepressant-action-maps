"""Biblioteca común de los resultados extendidos: regiones Desikan-Killiany, mapas (ENIGMA, PET, neuromaps, AHBA), modelos
nulos espaciales (rotación esférica con asignación húngara, Alexander-Bloch 2018 / Vázquez-Rodríguez 2019; variogramas con
BrainSMASH, Burt 2020), nulos de conjuntos de genes emparejados por expresión, FDR y figuras sobre la superficie cortical."""
import os as _os  # repository configuration: DATA_DIR = folder with the downloaded inputs (see README, "Configuration")
DATA_DIR = _os.environ.get("DATA_DIR", _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "../../..", "data_external")))
REPO_DIR = _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "../../.."))

import csv
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from scipy.stats import rankdata

# FINAL_ENVIO copy: read-only inputs taken from the original brainrender tree
RAIZ = Path(DATA_DIR)
AQUI = RAIZ / "resultados" / "comun"
ATLAS = RAIZ / "atlas"
N_ROT = 10000


# ------------------------------------------------------------------ regiones y centroides
def centroides_esfera():
    esferas = sorted((ATLAS / "_neuromaps").rglob("tpl-fsaverage_den-164k_hemi-*_sphere.surf.gii"))
    cents, nombres = {}, {}
    for lado, h in (("L", "lh"), ("R", "rh")):
        esf = next(e for e in esferas if f"hemi-{lado}" in e.name)
        xyz = nib.load(esf).darrays[0].data.astype(float)
        lab, _, nn = nib.freesurfer.read_annot(ATLAS / "freesurfer_icbm152" / "fsaverage_label" / f"{h}.aparc.annot")
        c, n = [], []
        for k, nombre in enumerate(nn):
            nombre = nombre.decode()
            if nombre in ("unknown", "corpuscallosum") or not (lab == k).any():
                continue
            v = xyz[lab == k].mean(0)
            c.append(v / np.linalg.norm(v)); n.append(nombre)
        cents[lado], nombres[lado] = np.array(c), n
    return cents, nombres


CENTS, NOMBRES = centroides_esfera()
REGIONES = [f"{n}_{l}" for l in ("L", "R") for n in NOMBRES[l]]  # 68 regiones corticales


def permutaciones_spin(n=N_ROT, semilla=1234):
    cache = AQUI / f"spin_dk_{n}.npy"
    if cache.exists():
        return np.load(cache)
    rng = np.random.default_rng(semilla)
    nL = len(NOMBRES["L"])
    out = np.zeros((n, len(REGIONES)), dtype=np.int16)
    for i in range(n):
        q, r = np.linalg.qr(rng.normal(size=(3, 3)))
        q = q @ np.diag(np.sign(np.diag(r)))
        if np.linalg.det(q) < 0:
            q[:, 0] *= -1
        idx = []
        for lado in ("L", "R"):
            c = CENTS[lado]
            rot = c @ q.T if lado == "L" else (c * [-1, 1, 1]) @ q.T * [-1, 1, 1]
            _, col = linear_sum_assignment(cdist(c, rot))
            idx.append(col if lado == "L" else col + nL)
        out[i] = np.concatenate(idx)
    np.save(cache, out)
    return out


def distancias_euclideas():
    """Distancias entre centroides MNI de las regiones (para BrainSMASH)."""
    c = np.load(RAIZ / "web_build" / "coords_estructuras.npz")
    xyz = np.array([c[f"dk_{r}"].mean(0) for r in REGIONES])
    return cdist(xyz, xyz)


# ------------------------------------------------------------------ mapas
def tabla(archivo, id_col=None):
    """Reads an atlas table keyed by structure id ('structure_id' in the English files, 'malla' in the Spanish originals)."""
    out = {}
    filas = list(csv.DictReader(open(archivo, encoding="utf-8-sig")))
    id_col = id_col or ("structure_id" if "structure_id" in filas[0] else "malla")
    for f in filas:
        for k, v in f.items():
            if k != id_col and v not in ("", None):
                try:
                    out.setdefault(k, {})[f[id_col]] = float(v)
                except ValueError:
                    pass
    return out


def vector(diccionario):
    return np.array([diccionario.get(f"dk_{r}", np.nan) for r in REGIONES], float)


# English column names of the distributed tables -> short keys used throughout the project scripts
CLAVE_ENIGMA = {"MDD_ADOLESCENT_THICKNESS": "MDDADOL_GROSOR", "MDD_RECURRENT_THICKNESS": "MDDREC_GROSOR", "MDD_RECURRENT_SUBCORTICAL_VOLUME": "MDDREC_SUBVOL",
                "MDD_THICKNESS": "MDD_GROSOR", "MDD_SURFACE_AREA": "MDD_AREA", "MDD_SUBCORTICAL_VOLUME": "MDD_SUBVOL", "BD_THICKNESS": "BD_GROSOR",
                "BD_SUBCORTICAL_VOLUME": "BD_SUBVOL", "OCD_THICKNESS": "TOC_GROSOR", "OCD_SUBCORTICAL_VOLUME": "TOC_SUBVOL", "SCZ_THICKNESS": "SCZ_GROSOR",
                "SCZ_SUBCORTICAL_VOLUME": "SCZ_SUBVOL"}
CLAVE_ESTADO = {"MYELIN": "MIELINA", "THICKNESS": "GROSOR"}


def enigma():
    t = tabla(ATLAS / "enigma_by_structure.csv")
    return {CLAVE_ENIGMA.get(k[:-2], k[:-2]): vector(v) for k, v in t.items() if k.endswith("_d")}


def pet():
    return {k: vector(v) for k, v in tabla(ATLAS / "receptors_by_structure.csv").items()}


def estado():
    return {CLAVE_ESTADO.get(k, k): vector(v) for k, v in tabla(ATLAS / "brain_state_by_structure.csv").items()}


def ahba():
    """Expresión AHBA (abagen, DK) ordenada como REGIONES: (genes, matriz reg×gen, donantes reg×gen por donante)."""
    a = np.load(AQUI / "ahba_dk.npz", allow_pickle=True)
    reg = list(a["regiones"])
    idx = [reg.index(r) for r in REGIONES]
    don = a["expr_donantes"]
    return list(a["genes"]), a["expr_media"][idx], (don[:, idx] if don.ndim == 3 else None), list(a["donantes"])


# ------------------------------------------------------------------ estadística
def spearman(x, y):
    ok = np.isfinite(x) & np.isfinite(y)
    return float(np.corrcoef(rankdata(x[ok]), rankdata(y[ok]))[0, 1]), int(ok.sum())


def p_spin(x, y, perms=None):
    """p bilateral rotando y (se conserva la autocorrelación); devuelve rho, p, n."""
    perms = permutaciones_spin() if perms is None else perms
    r, n = spearman(x, y)
    nul = np.array([spearman(x, y[p])[0] for p in perms])
    nul = nul[np.isfinite(nul)]
    return r, (1 + np.sum(np.abs(nul) >= abs(r))) / (1 + len(nul)), n


_SMASH = {}


def p_smash(x, y, n=10000, semilla=1):
    """p bilateral con mapas sustitutos de x que conservan su variograma (BrainSMASH, Burt 2020)."""
    from brainsmash.mapgen.base import Base
    clave = (x.tobytes(), n)
    if clave not in _SMASH:
        ok = np.isfinite(x)
        D = distancias_euclideas()[np.ix_(ok, ok)]
        sur = Base(x[ok], D, seed=semilla)(n=n)
        full = np.full((n, len(x)), np.nan); full[:, ok] = sur
        _SMASH[clave] = full
    r, _ = spearman(x, y)
    nul = np.array([spearman(s, y)[0] for s in _SMASH[clave]])
    nul = nul[np.isfinite(nul)]
    return (1 + np.sum(np.abs(nul) >= abs(r))) / (1 + len(nul))


def fdr(p):
    p = np.asarray(p, float); orden = np.argsort(p); q = np.empty_like(p)
    acum = np.minimum.accumulate((p[orden] * len(p) / np.arange(1, len(p) + 1))[::-1])[::-1]
    q[orden] = np.minimum(acum, 1)
    return q


def nulo_conjunto_genes(x, M, genes, conjunto, n=10000, semilla=7):
    """Correlación media de un conjunto de genes con x frente a conjuntos aleatorios del mismo tamaño emparejados por expresión
    media (deciles). Devuelve (rho_media, p, n_genes_en_conjunto)."""
    rng = np.random.default_rng(semilla)
    gi = [genes.index(g) for g in conjunto if g in genes]
    rho = np.array([spearman(x, M[:, j])[0] for j in range(M.shape[1])])
    media = np.nanmean(M, 0)
    dec = np.digitize(media, np.nanpercentile(media, np.arange(10, 100, 10)))
    obs = np.nanmean(rho[gi])
    por_dec = {d: np.where(dec == d)[0] for d in np.unique(dec)}
    nul = np.empty(n)
    for i in range(n):
        nul[i] = np.nanmean(rho[[rng.choice(por_dec[dec[j]]) for j in gi]])
    return float(obs), float((1 + np.sum(np.abs(nul - np.nanmean(nul)) >= abs(obs - np.nanmean(nul)))) / (1 + n)), len(gi), rho


# ------------------------------------------------------------------ figuras
def figura_cortex(valores, titulo, ruta, cmap="RdBu_r", vlim=None, etiqueta=""):
    """Vistas lateral y medial de ambos hemisferios (fsaverage5) coloreadas por región DK; guarda PNG 300 ppp y SVG."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from nilearn import datasets, plotting
    fs = datasets.fetch_surf_fsaverage("fsaverage5")
    vlim = vlim or float(np.nanmax(np.abs(valores)))
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.2), subplot_kw={"projection": "3d"})
    for k, (lado, h) in enumerate((("L", "left"), ("R", "right"))):
        lab, _, nn = nib.freesurfer.read_annot(ATLAS / "freesurfer_icbm152" / "fsaverage_label" / f"{'lh' if lado == 'L' else 'rh'}.aparc.annot")
        lab = lab[:10242]  # fsaverage5 = primeros 10 242 vértices de fsaverage
        dato = np.full(lab.shape, np.nan)
        for j, nombre in enumerate(nn):
            r = f"{nombre.decode()}_{lado}"
            if r in REGIONES:
                dato[lab == j] = valores[REGIONES.index(r)]
        for v, vista in enumerate(("lateral", "medial")):
            ax = axes[k * 2 + v]
            plotting.plot_surf_stat_map(fs[f"infl_{h}"], dato, hemi=h, view=vista, bg_map=fs[f"sulc_{h}"], cmap=cmap, vmax=vlim,
                                        symmetric_cbar=True, colorbar=(k == 1 and v == 1), axes=ax, figure=fig)
    fig.suptitle(titulo, fontsize=11)
    ruta = Path(ruta); ruta.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(ruta.with_suffix(".png"), dpi=300, bbox_inches="tight"); fig.savefig(ruta.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)
    return ruta.with_suffix(".png")


def figura_dispersion(x, y, xl, yl, titulo, ruta, texto=""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(4, 3.6))
    ok = np.isfinite(x) & np.isfinite(y)
    ax.scatter(x[ok], y[ok], s=18, c="#2b5d8a", alpha=0.8, edgecolor="white", linewidth=0.4)
    m, b = np.polyfit(x[ok], y[ok], 1); xs = np.linspace(x[ok].min(), x[ok].max(), 10)
    ax.plot(xs, m * xs + b, color="#b2182b", lw=1.2)
    ax.set_xlabel(xl); ax.set_ylabel(yl); ax.set_title(titulo, fontsize=10)
    if texto:
        ax.text(0.02, 0.98, texto, transform=ax.transAxes, va="top", fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    ruta = Path(ruta); ruta.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(ruta.with_suffix(".png"), dpi=300, bbox_inches="tight"); fig.savefig(ruta.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)
    return ruta.with_suffix(".png")


def figura_barras(nombres, valores, sig, titulo, ruta, xl="Spearman's ρ"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    orden = np.argsort(valores)
    fig, ax = plt.subplots(figsize=(5, 0.22 * len(nombres) + 1))
    cols = ["#b2182b" if s else "#9aa8b5" for s in np.array(sig)[orden]]
    ax.barh(np.array(nombres)[orden], np.array(valores)[orden], color=cols)
    ax.axvline(0, color="k", lw=0.6); ax.set_xlabel(xl); ax.set_title(titulo, fontsize=10)
    ax.spines[["top", "right"]].set_visible(False); ax.tick_params(axis="y", labelsize=7)
    ruta = Path(ruta); ruta.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(ruta.with_suffix(".png"), dpi=300, bbox_inches="tight"); fig.savefig(ruta.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)
    return ruta.with_suffix(".png")
