# Receptor-weighted action maps of antidepressants largely reproduce single target distributions

Code and derived results for the manuscript:

> Virto-Farfán CH, Váscones-Román FF, Virto Concha CA, Tafet GE. Receptor-weighted action maps of antidepressants largely reproduce single target distributions.

**Status:** Manuscript submitted to *Nature Mental Health*; under review. The article reference and the Zenodo DOI will be added on publication.

Receptor-weighted action maps of 14 antidepressants: predicted receptor occupancies from PDSP Ki values and clinical calibrations, combined with normative PET density maps into cortical action maps, compared with the ENIGMA major depressive disorder maps with spatial null models, clustering and decomposition into single-target maps.

Corresponding author: Carlos Hesed Virto Farfán, Centro de Investigación en Neurociencias (CENEURO), Universidad Andina del Cusco, Cusco, Peru (hesedvirto@gmail.com).

## Contents

| Path | Content |
|---|---|
| `analisis_extra` | Analysis and figure scripts, with their outputs (`salidas/`) and small input tables. (32 files) |
| `CITATION.cff` | How to cite this repository. |
| `figuras` | Final figures of the article (PNG, and PDF where available). (22 files) |
| `LICENSE` | MIT licence (code). |
| `LICENSE-DATA.md` | Licences of the derived data and figures. |
| `requirements-abagen.txt` | Separate environment for abagen (Allen data processing). |
| `requirements.txt` | Python packages and versions used. |

Folder names keep the authors' working layout (Spanish), so that the relative paths inside the scripts still work: `analisis_extra` = analyses and figures of the final submission; `salidas` = outputs; `figuras` = figures; `datos_entrada`/`datos_entrada_copia` = small input tables produced by earlier steps of the pipeline; `codigo_original`/`codigo_original_copia`/`codigo_copiado`/`codigo_base` = scripts of the original analysis; `comun` = shared helper library (Desikan–Killiany regions, spatial nulls, FDR).

### Scripts (in running order)

| Script | Purpose |
|---|---|
| `analisis_extra/codigo_original_copia/04_codigo/analisis_04.py` | Project 04 — Pharmacological brain atlas of antidepressants. |
| `analisis_extra/codigo_original_copia/04_codigo/revision_04.py` | Project 04 — analyses added after peer review. |
| `analisis_extra/codigo_original_copia/04_codigo/revision_04_h3.py` | Project 04 — H3 after peer review: predicted H1-receptor occupancy versus weight change across drugs. |
| `analisis_extra/codigo_original_copia/04_codigo/est04_incertidumbre.py` | Self-contained re-implementation of the primary model of analisis_04.py (same PDSP parsing, targets, calibrations, density maps, spin permutations), used to: (0) reproduce the primary numbers (rho, p_spin, ARI) from scratch; |
| `analisis_extra/codigo_original_copia/04_codigo/est04_decomposicion.py` | Formal test of the methodology reviewer's point that each drug map reproduces one target map. |
| `analisis_extra/codigo_original_copia/04_codigo/est04_h3_calib_corr.py` | H3 with corrected calibrations (mirtazapine H1 85%, nortriptyline NET 60%): H1 occupancies recomputed, Spearman + permutation p. |
| `analisis_extra/extra01_mapas_y_verificacion.py` | Rebuilds the action maps from the saved occupancies, checks that they reproduce Table 1 and exports the 68-region maps used by the 3D figures. |
| `analisis_extra/extra02_render_todo.py` | Renders every 68-region map exported by extra01 (14 drug maps, 21 target maps, adult MDD map) in six views with the project's MNI Desikan-Killiany meshes. |
| `analisis_extra/render3d.py` | Offscreen 3D rendering of 68-region Desikan-Killiany maps on the MNI meshes of the project atlas (brainrender/mallas_mni/ corteza_dk, the same meshes shown by the web viewers), with vedo/VTK. |
| `analisis_extra/extra03_figuras_2d.py` | Project 04: 2-D figures in Nature Mental Health format (≤180 mm wide, 5-7 pt Arial, ≥300 dpi). - Figure 4 redrawn from 04_results.json (missing Ki = hatched grey instead of blank, Okabe-Ito/viridis colour-blind safe). - Figure 5: … |
| `analisis_extra/extra04_figuras_3d.py` | Composes the 3D renders (extra02) into Figure 2 and Supplementary Figures 1-2 (180 mm wide, Arial 5-7 pt, TIFF 600 dpi + PDF). |
| `analisis_extra/fase3/render_superficie.py` | Renders each 68-region map on the closed fsaverage pial surface (FreeSurfer aparc annotation; medial wall grey). |
| `analisis_extra/fase3/figuras_fase3.py` | Final figures (phase 3): 3D renders, clustering, alignment and synthesis panels at journal size. |
| `analisis_extra/codigo_original_copia/comun/analisis.py` | Shared helper library: Desikan–Killiany regions, input maps (ENIGMA, PET, neuromaps, AHBA), spherical-rotation and variogram nulls, expression-matched gene-set nulls, FDR and cortical-surface figures. |

`analisis_extra/salidas_originales/` holds copies of the outputs of the original pipeline (`04_results.json`, `04_revision.json`, `04_h3.json`, `04_ki_table.csv`, `04_enigma_correspondence.csv`, and `pillinger_weight.json` with the weight-change estimates parsed from Pillinger et al. 2025). The scripts read them from `DATA_DIR/resultados/04_codigo/salidas/`; copy this folder there to rerun the figure scripts without rerunning the whole analysis. `build_edits.py` and `informe_04.py` (manuscript edits and report) and the manuscript-building scripts of `fase3/` are not included.

Scripts that only assembled the manuscript, supplement, cover letter or reference checks are not included (the manuscript is unpublished).

## What is not included

- The manuscript, supplementary material and cover letter (unpublished).
- Third-party data that can be downloaded from their providers (see *Data sources*); they are cited and linked instead.
- Participant-level or raw imaging data of any kind.
- Temporary and working files, logs and caches.
- The intermediate 3D renders (`salidas/render*`, about 300 MB; regenerated by `extra02_render_todo.py` and `fase3/render_superficie.py`).
- The supplementary table of Hansen et al. (2022) used as an input (`descargas_hansen/Table_S3.xlsx`; download it from the journal).
- The drug-level PDSP Ki records are summarised in `analisis_extra/salidas_originales/04_ki_table.csv`; the full database is downloaded from PDSP.

## Requirements

- Python 3.13 (main analyses): `pip install -r requirements.txt`.
- Python 3.11 with abagen 0.1.3 (Allen Human Brain Atlas processing; abagen 0.1.3 does not run with pandas >= 2): `pip install -r requirements-abagen.txt`.

## Configuration

The scripts originally used absolute paths of the authors' computer. They now read the location of the input data from the environment variable `DATA_DIR` (default: `data_external/` at the root of this repository, ignored by git). `REPO_DIR` is the repository root and is computed automatically.

```bash
# Linux / macOS
export DATA_DIR=/path/to/inputs
# Windows PowerShell
$env:DATA_DIR = 'D:\path\to\inputs'
```

`DATA_DIR` must reproduce the folder layout used by the authors. The scripts read these paths under `DATA_DIR`:

- `atlas`
- `mallas_mni/corteza_dk`
- `manuscritos/ARTICULOS/04 - Atlas farmacológico de los antidepresivos/2_PROYECTO/codigo_y_datos/salidas/04_h3.json`
- `resultados/04_codigo/salidas/04_results.json`
- `resultados/04_codigo/salidas/pillinger_weight.json`

`atlas/` holds the downloaded sources (for example `atlas/enigma/`, `atlas/_neuromaps/`, `atlas/freesurfer_icbm152/` with the fsaverage Desikan–Killiany annotation, `atlas/siletti2023/`). Paths under `resultados/` and `revision_*` are outputs of the earlier steps of the analysis (original pipeline and statistical review); where those scripts are part of this repository they are listed above, and copies of the small intermediate tables are provided in `analisis_extra/datos_entrada*/` when they were available.

## How to reproduce

1. Create the environment(s) listed under *Requirements*.
2. Download the data sources below and place them under `DATA_DIR` (see *Configuration*).
3. Run the scripts in the order of the table above, from the folder that contains each script (for example `cd analisis_extra && python script.py`). Random seeds are fixed inside the scripts; outputs are written next to the scripts (`salidas/`) and figures to `figuras/`.
4. Compare the outputs with the tables and JSON files distributed here.

## Data sources

Download each source from its provider and cite it:

- **PDSP Ki database (NIMH Psychoactive Drug Screening Program)** — https://pdsp.unc.edu/databases/kidb.php. Roth BL, Lopez E, Patel S, Kroeze WK. The multiplicity of serotonin receptors: uselessly diverse molecules or an embarrassment of riches? Neuroscientist. 2000;6:252–262. Terms: public domain (NIMH PDSP); cite the database and the original Ki studies.
- **Normative PET receptor and transporter atlas** — https://github.com/netneurolab/hansen_receptors. Hansen JY, et al. Mapping neurotransmitter systems to the structural and functional organization of the human neocortex. Nat Neurosci. 2022;25:1569–1581. https://doi.org/10.1038/s41593-022-01186-3. Terms: CC BY-NC-SA 4.0.
- **neuromaps (normative brain maps and transformations)** — https://github.com/netneurolab/neuromaps. Markello RD, et al. neuromaps: structural and functional interpretation of brain maps. Nat Methods. 2022;19:1472–1479. https://doi.org/10.1038/s41592-022-01625-w. Terms: per map (most CC BY-NC-SA 4.0; [11C]PBR28 TSPO map MIT; HCP-derived maps under the HCP Open Access Data Use Terms).
- **Allen Human Brain Atlas (microarray)** — https://human.brain-map.org. Hawrylycz MJ, et al. An anatomically comprehensive atlas of the adult human brain transcriptome. Nature. 2012;489:391–399. https://doi.org/10.1038/nature11405. Terms: Allen Institute terms of use (non-commercial research use with citation).
- **ENIGMA Toolbox (case-control summary statistics, HCP connectivity matrices)** — https://github.com/MICA-MNI/ENIGMA. Larivière S, et al. The ENIGMA Toolbox: multiscale neural contextualization of multisite neuroimaging datasets. Nat Methods. 2021;18:698–700. https://doi.org/10.1038/s41592-021-01186-4. Terms: BSD-3-Clause (toolbox); cite the ENIGMA working-group papers of each map; HCP data under the HCP Open Access Data Use Terms.
- **ENIGMA MDD cortical maps (adult and adolescent)** — https://github.com/MICA-MNI/ENIGMA. Schmaal L, et al. Cortical abnormalities in adults and adolescents with major depression based on brain scans from 20 cohorts worldwide in the ENIGMA Major Depressive Disorder Working Group. Mol Psychiatry. 2017;22:900–909. https://doi.org/10.1038/mp.2016.60. Terms: distributed with the ENIGMA Toolbox; supplementary tables from the journal.
- **Network meta-analysis of antidepressant physiological effects (weight change, supplementary appendix)** — Lancet supplementary appendix of the article. Pillinger T, et al. The effects of antidepressants on cardiometabolic and other physiological parameters: a systematic review and network meta-analysis. Lancet. 2025;406:2063–2077. Terms: CC BY (article and appendix); only the published weight-change estimates are used.
- **fsaverage surface and Desikan–Killiany annotation (FreeSurfer, via neuromaps)** — https://surfer.nmr.mgh.harvard.edu. Fischl B. FreeSurfer. NeuroImage. 2012;62:774–781. https://doi.org/10.1016/j.neuroimage.2012.01.021; Desikan RS, et al. NeuroImage. 2006;31:968–980. https://doi.org/10.1016/j.neuroimage.2006.01.021. Terms: FreeSurfer Software License Agreement (https://surfer.nmr.mgh.harvard.edu/fswiki/FreeSurferSoftwareLicense).

## Licence

Code: MIT (`LICENSE`). Derived data and figures: see `LICENSE-DATA.md` (CC BY 4.0 unless a source requires otherwise).

## Citation

Please cite the article (reference to be added on publication) and this repository (`CITATION.cff`), together with the original data sources.
