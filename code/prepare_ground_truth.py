#!/usr/bin/env python3
"""
prepare_ground_truth.py — build ground_truth/{italy,france,spain}/ from the authoritative sources.

Local-only: it reads raw_authorative/ (files from the synthetic populations' authors that also
carry synthetic columns, never uploaded) and writes real-only ground truth in one layout per country:

    ground_truth/<country>/
        census/            age pyramid, household sizes, region counts, area map (real only)
        mobility/          origin-destination probabilities
        contact_matrices/  household contact surveys used as references
        geography/         region polygons for the error map

Sources
-------
    italy    the published Italy package, ita/ground_truth/ (copied as is; no restricted/ data)
    france   raw_authorative/france/figures/ (the French author's Nextcloud files; age and départements are the
             metro-only versions agreed on 2026-10-08) + the France package's idf area, contact
             matrices and département shapes
    spain    raw_authorative/spa/DATASETS_SPAIN/ (the Spanish author's 2026-11-19 release) + the Spain contact
             matrices and the province shapes built from INE's 2026 section shapefile

Usage
-----
    python3 prepare_ground_truth.py [--italy-gt DIR] [--france-package-gt DIR] [--spain-contacts DIR]
                                    [--spain-shapes DIR] [--output-dir DIR]
"""
import argparse
import json
import os
import shutil

import geopandas as gpd
import polars as pl

HERE = os.path.dirname(os.path.abspath(__file__))
VALIDATION_ROOT = os.path.dirname(HERE)
SIESTA_ROOT = os.path.dirname(VALIDATION_ROOT)
RAW = os.path.join(VALIDATION_ROOT, 'raw_authorative')

MADRID_CITY = '28079'  # INE municipality code (CPRO + CMUN)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--italy-gt', default='/tmp/Italy/ita/ground_truth')
    p.add_argument('--france-package-gt', default='/tmp/France/fra_validation/ground_truth')
    p.add_argument('--spain-contacts', default=os.path.join(
        SIESTA_ROOT, 'SiestaWP14/data/preprocessed_data/contact_matrices_spa'))
    p.add_argument('--spain-shapes', default=os.path.join(SIESTA_ROOT, 'validation/spain/validation_data/datasets'))
    p.add_argument('--output-dir', default=os.path.join(VALIDATION_ROOT, 'ground_truth'))
    return p.parse_args()


def log(msg: str) -> None:
    print(f'[prepare_ground_truth] {msg}', flush=True)


def write_csv(df: pl.DataFrame, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.write_csv(path)
    log(f'  {os.path.relpath(path, VALIDATION_ROOT)}: {df.height:,} rows')


def copy_files(src_dir: str, dst_dir: str, names: list[str] | None = None) -> None:
    os.makedirs(dst_dir, exist_ok=True)
    for name in names or sorted(os.listdir(src_dir)):
        if name.startswith('.'):
            continue
        shutil.copy2(os.path.join(src_dir, name), os.path.join(dst_dir, name))
        log(f'  {os.path.relpath(os.path.join(dst_dir, name), VALIDATION_ROOT)} (copied)')


def check_unit_rows(flux: pl.DataFrame, keys: list[str], label: str) -> None:
    sums = flux.group_by(keys).agg(pl.col('probability_gt').sum())['probability_gt']
    log(f'  {label}: {flux.height:,} routes, {sums.len():,} origins, row sums {sums.min():.6f}–{sums.max():.6f}')


# ── Italy ─────────────────────────────────────────────────────────────────────
def build_italy(src: str, out: str) -> None:
    log(f'Italy <- {src}')
    if os.path.isdir(os.path.join(src, 'restricted')):
        raise ValueError(f'{src} contains restricted/ (2001 microdata); use the published package.')
    for sub in ('census', 'mobility', 'contact_matrices', 'geography'):
        copy_files(os.path.join(src, sub), os.path.join(out, sub))


# ── France ────────────────────────────────────────────────────────────────────
def build_france(package_gt: str, out: str) -> None:
    src = os.path.join(RAW, 'france', 'figures')
    log(f'France <- {src} + {package_gt}')
    census = os.path.join(out, 'census')

    # Leading unnamed column is the pandas index of the French author's export
    age = pl.read_csv(os.path.join(src, 'figure_1_data_France.csv')).select('age', 'sex', 'count')
    write_csv(age.sort('age', 'sex'), os.path.join(census, 'fra_age_pyramid_real.csv'))

    # Header is swapped in the French author's file: 'count' holds the size, 'sze' the count.
    # Its last class is labelled 6; it is 6 or more, as everywhere else ('6+').
    hh = pl.read_csv(os.path.join(src, 'figure_2_data_France.csv')).select(
        pl.col('count').alias('size'), pl.col('sze').alias('count')).sort('size')
    if hh['size'].to_list() != [1, 2, 3, 4, 5, 6]:
        raise ValueError(f'France: unexpected household sizes {hh["size"].to_list()}')
    hh = hh.with_columns(pl.col('size').cast(pl.Utf8).replace('6', '6+'))
    write_csv(hh, os.path.join(census, 'fra_household_real.csv'))

    reg = pl.read_csv(os.path.join(src, 'population_departments_France_data.csv'),
                      schema_overrides={'REGION': pl.Utf8}).select('REGION', 'count')
    write_csv(reg.sort('REGION'), os.path.join(census, 'fra_region_count_real.csv'))
    if reg['count'].sum() != age['count'].sum():
        raise ValueError(f'France: départements ({reg["count"].sum():,}) != age pyramid ({age["count"].sum():,})')

    # Same polygons and real counts as raw_authorative/france/idf_area.geojson, without population_synth
    copy_files(os.path.join(package_gt, 'census'), census, ['fra_idf_area_real.geojson'])

    flux = (pl.read_csv(os.path.join(src, 'figure_4_France.csv'),
                        schema_overrides={'origin_ID': pl.Utf8, 'dest_ID': pl.Utf8})
            .select(pl.col('origin_ID').str.zfill(5), pl.col('dest_ID').str.zfill(5), 'activity_type', 'probability_gt')
            .sort('origin_ID', 'activity_type', 'dest_ID'))
    os.makedirs(os.path.join(out, 'mobility'), exist_ok=True)
    flux.write_parquet(os.path.join(out, 'mobility', 'fra_flux_gt.parquet'))
    check_unit_rows(flux, ['origin_ID', 'activity_type'], 'mobility/fra_flux_gt.parquet')

    copy_files(os.path.join(package_gt, 'contact_matrices'), os.path.join(out, 'contact_matrices'))
    copy_files(os.path.join(package_gt, 'geography'), os.path.join(out, 'geography'))


# ── Spain ─────────────────────────────────────────────────────────────────────
def build_spain(contacts_dir: str, shapes_dir: str, out: str) -> None:
    src = os.path.join(RAW, 'spa', 'DATASETS_SPAIN')
    log(f'Spain <- {src} + {contacts_dir} + {shapes_dir}')
    census = os.path.join(out, 'census')

    age = pl.read_csv(os.path.join(src, '1_spa_age_pyramid_real.csv')).select('age', 'sex', 'count')
    write_csv(age.sort('age', 'sex'), os.path.join(census, 'spa_age_pyramid_real.csv'))

    hh = pl.read_csv(os.path.join(src, '2_spa_household_real.csv'), schema_overrides={'size': pl.Utf8})
    write_csv(hh.select('size', 'count').sort('size'), os.path.join(census, 'spa_household_real.csv'))

    reg = pl.read_csv(os.path.join(src, '5_spa_region_count_real.csv')).select(
        pl.col('code').alias('REGION'), 'count', pl.col('REGION').alias('den'))
    write_csv(reg.sort('REGION'), os.path.join(census, 'spa_region_count_real.csv'))

    # Census sections: real columns only; census_tract_ID lost its leading zero -> 10-digit CUSEC
    area = gpd.read_file(os.path.join(src, '4_spa_area_error.geojson'),
                         columns=['census_tract_ID', 'area_km2', 'population_real'])
    area['CUSEC'] = area['census_tract_ID'].astype('int64').astype(str).str.zfill(10)
    # Polygons with no data at all (no real population, no area, no synthetic agent): not ground truth
    empty = area['population_real'].isna()
    log(f'  4_spa_area_error.geojson: dropping {int(empty.sum())} sections with no real population '
        f'({int((empty & area["CUSEC"].str.startswith(MADRID_CITY)).sum())} in Madrid city)')
    area = area[~empty]
    if (area['population_real'] % 1 != 0).any():
        raise ValueError('Spain: non-integer population_real in 4_spa_area_error.geojson')
    area['population_real'] = area['population_real'].astype('int64')
    madrid = area[area['CUSEC'].str.startswith(MADRID_CITY)][['CUSEC', 'area_km2', 'population_real', 'geometry']]
    path = os.path.join(census, 'spa_area_real_madrid.geojson')
    madrid.to_file(path, driver='GeoJSON')
    log(f'  {os.path.relpath(path, VALIDATION_ROOT)}: {len(madrid):,} Madrid-city sections '
        f'({madrid["population_real"].sum():,} residents, {madrid.crs})')

    with open(os.path.join(src, '3_spa_flux.json')) as fh:
        raw_flux = json.load(fh)
    flux = (pl.DataFrame([(o, d, p) for o, dests in raw_flux.items() for d, p in dests.items()],
                         schema={'origin_ID': pl.Utf8, 'dest_ID': pl.Utf8, 'probability_gt': pl.Float64},
                         orient='row')
            .sort('origin_ID', 'dest_ID'))
    os.makedirs(os.path.join(out, 'mobility'), exist_ok=True)
    flux.write_parquet(os.path.join(out, 'mobility', 'spa_flux_gt.parquet'))
    check_unit_rows(flux, ['origin_ID'], 'mobility/spa_flux_gt.parquet')

    copy_files(contacts_dir, os.path.join(out, 'contact_matrices'))
    copy_files(shapes_dir, os.path.join(out, 'geography'),
               sorted(f for f in os.listdir(shapes_dir) if f.startswith('spa_reg_shape.')))


def main() -> None:
    args = parse_args()
    for country in ('italy', 'france', 'spain'):
        d = os.path.join(args.output_dir, country)
        if os.path.isdir(d) and any(not f.startswith('.') for f in os.listdir(d)):
            raise SystemExit(f'{d} is not empty; remove it first to rebuild.')
    build_italy(args.italy_gt, os.path.join(args.output_dir, 'italy'))
    build_france(args.france_package_gt, os.path.join(args.output_dir, 'france'))
    build_spain(args.spain_contacts, args.spain_shapes, os.path.join(args.output_dir, 'spain'))
    log(f'Done -> {args.output_dir}')


if __name__ == '__main__':
    main()
