# Spain ground truth from the INE website

INE asked that its data are downloaded from its website, not redistributed. These scripts download
the original INE files and build the INE part of `ground_truth/spain/` from them:

```bash
bash get_ground_truth/spa/get_spain_ground_truth.sh [--download-dir DIR] [--output-dir DIR] [--keep-downloads]
```

It needs `requests` and `fastexcel` on top of `requirements.txt`, downloads about 900 MB (a few
minutes), then builds in about 20 s. The two steps can also be run separately:

1. `download_ine.py`: saves the INE files, unchanged, in `downloads/`. Files already there are skipped.
2. `build_ground_truth.py`: builds the files below (`--only age household population flux` builds
   only some of them).

| Output | INE source | What |
|---|---|---|
| `census/spa_age_pyramid_real.csv` | [Table 68520](https://www.ine.es/jaxiT3/Tabla.htm?t=68520), 1 Jan 2025 | Population by single year of age (100 = 100+) and sex (0 = M, 1 = F); Spain minus Ceuta and Melilla |
| `census/spa_household_real.csv` | [Encuesta Continua de Hogares 2020 microdata](https://www.ine.es/ftp/microdatos/ech/datos_2020.zip) | Number of **sample** households by size (`TAMTOHO`, 6+), unweighted: only the shares are comparable |
| `census/spa_region_count_real.csv` | [Table 65031](https://www.ine.es/jaxiT3/Tabla.htm?t=65031), Padrón 2025 | Population of the 50 provinces (Ceuta and Melilla excluded) |
| `census/spa_area_real_madrid.geojson` | Table 65031 + [census-section boundaries 2026](https://www.ine.es/dyngs/DAB/index.htm?cid=1389) | Madrid-city census sections: `CUSEC`, `area_km2`, `population_real` (EPSG:32629); sections with no published population are dropped |
| `mobility/spa_flux_gt.parquet` | [Daily mobility from mobile phones, Jan–Nov 2021](https://ine.es/experimental/movilidad/movilidad_cotidiana_enero_noviembre_2021.zip) (experimental statistics), tables 1.3 | Share of the residents of each mobility area found in each area: mean daily flow over the June, September, October and November 2021 files, flows of Ceuta/Melilla areas and to `OFF`/`SIN` dropped, normalised per origin |
| `geography/spa_reg_shape.*` | Census-section boundaries 2026 | Sections dissolved by province (`COD_PROV`, `NAME`), WGS84 |

`contact_matrices/` is not INE data and is not touched.

The scripts port `../spa_raw/download_preprocess_datasets_Spain.ipynb`, the notebook of the Spanish
synthetic population's author (real columns only), followed by the Spain step of `code/prepare_ground_truth.py`. Checked on
2026-11-26: the files they build match the ones in `ground_truth/spain/` built from that author's
2026-11-19 release.

Licence: CC BY 4.0, [INE legal notice](https://www.ine.es/aviso_legal). Source: "Sitio web del
INE: www.ine.es"; derived files: "Elaboración propia con datos extraídos del sitio web del INE".
