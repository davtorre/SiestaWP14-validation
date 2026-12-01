# SIESTA synthetic population validation

Compares the synthetic population (Italy, France or Spain) with its country's ground truth
and produces the validation figures and statistics as shown in [Synthetic populations for epidemic, demographic and mobility modeling](https://arxiv.org/pdf/2610.21784) (Torre et al. - 2026)

## Installation

Python ≥ 3.10. From the repository folder:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

`validate.sh` activates this `.venv/` by itself, so later runs need no `source`.

## Usage

```bash
bash validate.sh COUNTRY SYNTHPOP_DIR [--output-dir DIR] [--subset CODES] [--figures-only]
```

- `COUNTRY`: `italy`, `france` or `spain` (also `ita`, `fra`, `spa`).
- `SYNTHPOP_DIR`: the folder where the country's zips were expanded. It is searched recursively, so
  it can be the population folder itself or its parent.
- `--output-dir`: default `output/<country>/`.
- `--subset`: a few province / département codes, for a quick test (errors are then meaningless,
  because the ground truth covers the whole country).
- `--figures-only`: redraw the figures from an existing `OUTPUT_DIR/datasets`.

Without `.venv/`, `validate.sh` uses `python3` from `PATH`, which then needs the packages in
`requirements.txt`. The figures use Liberation Sans, bundled in
`code/validation_lib/fonts/` (SIL Open Font License 1.1). `pdfunite` (poppler), if installed,
merges the figures into one PDF.

## Inputs

| Country | Unzip into `SYNTHPOP_DIR` | Files read |
|---|---|---|
| Italy | `population_italy.zip` | `<province>_synth_pop.parquet` |
| France | `population_france.zip` **and** `buildings_france.zip` | `Population_synthetique_dep_<dep>.parquet`, `buildings_<dep>.parquet` (Ile-de-France only, for the Paris map) |
| Spain | `population_spain.zip` | `province_<code>_population.parquet` |

The schedules zips are not used. A file found twice (e.g. a zip expanded twice) stops the run:
keep one copy.

## Outputs (in `OUTPUT_DIR`)

| Path | Content |
|---|---|
| `datasets/` | The synth-vs-real comparison datasets behind every figure (`<id>_*.csv`, `<id>_area_error.geojson`) |
| `figures/` | `<id>_domain_check`, `_age_household_error`, `_od_flow`, `_od_flow_heatmap`, `_population_error_map`, `_contact_matrices_overview`, `_contact_matrix_validation`, `_contact_matrix_legend` (PDF + PNG) |
| `stats/` | The statistics of each figure (`.txt`), the contact-matrix table (`.tex`) and rebinned matrices (`.csv`) |
| `<id>_validation.pdf` | All figures in one PDF |
| `<id>_validation.log` | Log of both steps |

## How it works

1. `code/build_datasets.py`: a reader per country (`code/validation_lib/readers/<country>.py`)
   aggregates the population one file at a time, then `code/validation_lib/datasets.py` merges the
   aggregates with `ground_truth/<country>/` and writes `datasets/`.
2. `code/make_figures.py` reads `datasets/` back and draws the figures with
   `code/validation_lib/results_figures.py` and `contact_figures.py`. These are the ports of the
   notebooks `SIESTA_Results_Collection.ipynb` and `SIESTA_Contact_Matrices_v2.ipynb` used by the
   earlier Italy and France validation packages, with per-country settings in
   `code/validation_lib/countries.py`.

Checked on 2026-11-25 against the earlier packages, on the same populations: every Italy and
France figure is pixel-identical and every dataset and statistic identical.

### Definitions per country

| | Italy | France | Spain |
|---|---|---|---|
| Household | `dwelling_id` | `dwelling_id`, collective housing excluded | consecutive rows with the same (`dwelling_id`, `household_type`) |
| Commuters (OD flow) | workers `ms_01..ms_06` + university students; origin = municipality of `SEZ21_ID`, destination = municipality of `building_id` | workers + school pupils (Maternelle/Ecole/College/Lycee); home commune → `cell_dest` | agents with a `sector` (workers); `cell_group` → `cell_dest` |
| OD routes compared | synthetic and ground-truth routes | synthetic routes only | synthetic and ground-truth routes |
| Regions | provinces, via municipality lookup | départements, `code[:2]` | provinces, from the file name |
| City map | Rome census tracts (`SEZ21_ID`) | Paris area communes/arrondissements (building coordinates) | Madrid census sections (`CUSEC`) |
| Age classes in the age figure | 5-year, 75+ | the French author's 10 classes, 80+ | 5-year, 75+ |
| Contact matrix | 5-year bands | single years | 5-year bands |

Sex is 0 = male, 1 = female everywhere.

## Ground truth (`ground_truth/`)

Real data only, in the format the validation reads. Italy and France are complete in the repository
and need no preparation.

The Spain `census/`, `mobility/` and `geography/` files are **not** distributed: INE asked that its
data are downloaded from its website. Build them once before validating Spain with

```bash
bash get_ground_truth/spa/get_spain_ground_truth.sh
```

which downloads the INE files (~900 MB) and writes them into `ground_truth/spain/`
(details in `get_ground_truth/spa/README.md`).

| Country | Files | Source | Licence |
|---|---|---|---|
| Italy | `census/` age pyramid, household sizes, province counts, municipality→province lookup, Rome tracts | ISTAT 2021 census by census tract | CC BY 4.0 |
| | `mobility/ita_od_probability.parquet` | ISTAT 2011 commuting matrices remapped to 2022 municipalities; see SYNTHETIC POPULATION GENERATION > Italy > Activity assignation > Spatial allocation in Supplementary Materials | CC BY 4.0 |
| | `geography/ita_reg_shape.*` | ISTAT boundaries 2021 (ProvCM2021_g) | CC BY 4.0 |
| France | `census/` age pyramid (10 classes), département counts | INSEE base-ic-evol-struct-pop 2021, metropolitan France, aggregated by the French synthetic population's author | Licence Ouverte 2.0 |
| | `census/fra_household_real.csv` | INSEE RP 2021, detailed table MEN4 ([`TD_MEN4_2021`](https://www.insee.fr/fr/statistiques/8205233)), `NB` summed by household size `NPERC` over **all** rows by the French synthetic population's author. | Licence Ouverte 2.0 (Etalab) |
| | `census/fra_idf_area_real.geojson` | 915 Île-de-France communes / Paris arrondissements (how they were picked from the 1,288 is not recorded). Polygons: IGN CONTOURS-IRIS (the `iris.gpkg` of the French synthetic population's author) dissolved by commune. `population_real`: INSEE [`base-ic-evol-struct-pop-2021`](https://www.insee.fr/fr/statistiques/8268806) through `buildpool`, from the French author's preprocessing (age/sex split with truncation, about −0.2% vs `P21_POP`), summed by commune | Licence Ouverte 2.0 (INSEE, IGN) |
| | `mobility/fra_flux_gt.parquet` | INSEE 2021 commuting flows: workers from [`base-flux-mobilite-domicile-lieu-travail-2021`](https://www.insee.fr/fr/statistiques/8201899) (`CODGEO` → `DCLT`, weighted by `NBFLUX_C21_ACTOCC15P`); pupils from [`RP2021_mobsco`](https://www.insee.fr/fr/statistiques/8205892) (corrected 2025-12-16; residence `ARM`/`COMMUNE` → `DCETUF`, weighted by `IPONDI`; `AGEREV10` 03–05 → Maternelle, 06 → Ecole, 11 → College, 15 → Lycee). Metropolitan origins, normalised per (origin, activity type): 1,354,993 routes. Flows below 200 commuters are orders of magnitude (INSEE) | Licence Ouverte 2.0 (INSEE) |
| | `geography/fra_reg_shape.*` | `departements.geojson` from [gregoiredavid/france-geojson](https://github.com/gregoiredavid/france-geojson) (`code` renamed `REGION`): IGN Admin Express COG 2018 outlines, simplified with mapshaper; codes and names from the INSEE COG 2018 | Licence Ouverte (Etalab), as stated by the repository |
| Spain | `census/spa_age_pyramid_real.csv` | INE table 68520 (Estadística Continua de Población), 1 Jan 2025, Spain minus Ceuta and Melilla | CC BY 4.0 |
| | `census/spa_household_real.csv` | INE Encuesta Continua de Hogares 2020 microdata, unweighted sample households (only shares are comparable) | CC BY 4.0 |
| | `census/spa_region_count_real.csv` | INE table 65031 (Padrón 2025), 50 provinces | CC BY 4.0 |
| | `census/spa_area_real_madrid.geojson` | INE table 65031 + census-section boundaries 2026; Madrid-city sections, 34 empty sections dropped | CC BY 4.0 |
| | `mobility/spa_flux_gt.parquet` | INE experimental statistics, daily mobility from mobile phones 2021 (Jun, Sep, Oct, Nov) | CC BY 4.0 |
| | `geography/spa_reg_shape.*` | INE census-section boundaries 2026, dissolved by province | CC BY 4.0 |
| All | `contact_matrices/` | Prem et al. 2017 (CC BY 4.0), Prem et al. 2021 (GPL-3.0), Mistry et al. 2021 (Apache-2.0); Italy also POLYMOD, Mossong et al. 2008 (**CC BY-NC 4.0**) | as listed |

Not included: the Italian household-configuration ground truth (ISTAT 2001 microdata, restricted).

Before publishing, check the POLYMOD (non-commercial) and Prem 2021 (GPL-3.0) licences.
