"""France: one Population_synthetique_dep_<dep>.parquet per département (population_france.zip)
plus buildings_<dep>.parquet (buildings_france.zip), needed for the Ile-de-France map.

Definitions (from the France validation package, itself from SiestaWP14/code/france_validation/
build_france_validation_datasets.py):

  coding            the parquet files use the recoded upload format (activity 0 = worker,
                    1 = no destination, 2 = student; household_type 9 = collective housing);
                    they are mapped back to the original coding (worker = 1, collective = 8)
                    so the definitions below stay the French author's. Original-coding CSVs are read as is.
  age, sex          sex 0 = male, 1 = female; single-year ages, top-coded at 100
  household size    persons per dwelling_id, sizes 1..5 and 6+, excluding collective housing
                    (not in the reference household counts either)
  départements      first two characters of the home commune `code` (01..95, 2A, 2B)
  OD flux           origin_ID = home commune; dest_ID = cell_dest ('WP_' stripped, zero-padded
                    to 5); activity_type: WP = worker; Maternelle / Ecole / College / Lycee =
                    student with ref_dest MAT_ / ELE_ / COL_ / LYC_ (university students have no
                    ground truth and are left out). Only synthetic routes are kept.
  contacts          household co-presence on single-year ages (0..99, 99 = 99+): every ordered
                    pair of distinct dwelling members adds one contact to (part_age, cnt_age)
  Paris area        each dwelling is placed at its building's coordinate (EPSG:2154) and counted
                    in the Ile-de-France commune / arrondissement polygon containing it
"""
import re

import geopandas as gpd
import polars as pl

from ..countries import COUNTRIES
from ..datasets import find_files, gt_path, order_sizes, select_subset, sum_by

COUNTRY = COUNTRIES['france']
POPULATION_FILES = 'Population_synthetique_dep_<dep>.parquet'
POP_FILE_RE = re.compile(r'Population_synthetique_dep_(\w+)\.(?:parquet|csv)')
BUILDINGS_FILE_RE = re.compile(r'buildings_(\w+)\.(?:parquet|csv)')
FLUX_MERGE = 'synth_only'
AREA_GT = 'fra_idf_area_real.geojson'

MAX_AGE = 100                 # single-year age pyramid, 100 = 100+
MAX_AGE_CONTACTS = 99         # contact matrix ages 0..99, 99 = 99+
MAX_HOUSEHOLD_SIZE = 6
IDF_DEPARTMENTS = {'75', '77', '78', '91', '92', '93', '94', '95'}
SCHOOL_TYPES = {'MAT': 'Maternelle', 'ELE': 'Ecole', 'COL': 'College', 'LYC': 'Lycee'}
EXCLUDED_HOUSEHOLD_TYPE = '8'
POP_COLUMNS = ['code', 'dwelling_id', 'household_type', 'age', 'sex', 'activity', 'cell_dest', 'ref_dest']
CRS_FRANCE = 2154
RECODED_ACTIVITY_TO_ORIGINAL = {'0': '1', '1': '0', '2': '2'}
RECODED_COLLECTIVE_HOUSEHOLD_TYPE = '9'


def find_population_files(synthpop_dir: str, subset: list[str] | None) -> dict[str, str]:
    files = find_files(synthpop_dir, POP_FILE_RE, 'département')
    return select_subset(files, subset, lambda s: s.zfill(2), 'Département(s)')


def load_department(path: str) -> pl.DataFrame:
    """One département in the original coding (strings, zero-padded commune codes)."""
    if path.endswith('.parquet'):
        pop = pl.read_parquet(path, columns=POP_COLUMNS).with_columns(pl.all().cast(pl.Utf8))
        pop = pop.with_columns(
            pl.col('code').str.zfill(5),
            pl.col('activity').replace_strict(RECODED_ACTIVITY_TO_ORIGINAL),
            # only the collective-housing type is used downstream (household-size exclusion)
            pl.when(pl.col('household_type') == RECODED_COLLECTIVE_HOUSEHOLD_TYPE)
            .then(pl.lit(EXCLUDED_HOUSEHOLD_TYPE)).otherwise(pl.lit('recoded_') + pl.col('household_type'))
            .alias('household_type'))
    else:
        pop = pl.read_csv(path, columns=POP_COLUMNS, infer_schema_length=0)
    return pop.with_columns(pl.col('age').cast(pl.Float64).cast(pl.Int64).clip(upper_bound=MAX_AGE),
                            pl.col('sex').cast(pl.Float64).cast(pl.Int64))


def flux_counts(pop: pl.DataFrame) -> pl.DataFrame:
    school_prefix = pl.col('ref_dest').str.extract(r'^([A-Z]+)_')
    typed = pop.with_columns(
        pl.when(pl.col('activity') == '1').then(pl.lit('WP'))
        .when(pl.col('activity') == '2').then(school_prefix.replace_strict(SCHOOL_TYPES, default=None))
        .otherwise(None).alias('activity_type'))
    return (typed.filter(pl.col('activity_type').is_not_null())
            .select(pl.col('code').alias('origin_ID'),
                    pl.col('cell_dest').str.replace(r'^WP_', '').str.zfill(5).alias('dest_ID'),
                    'activity_type')
            .group_by('origin_ID', 'dest_ID', 'activity_type').agg(pl.len().alias('n')))


def contact_counts(pop: pl.DataFrame) -> pl.DataFrame:
    """Ordered pairs of distinct dwelling members, by (part_age, cnt_age)."""
    comp = pop.group_by('dwelling_id', 'age').agg(pl.len().alias('n'))
    pairs = comp.join(comp, on='dwelling_id', suffix='_c')
    return (pairs.with_columns(
                pl.when(pl.col('age') == pl.col('age_c'))
                .then(pl.col('n') * (pl.col('n') - 1))
                .otherwise(pl.col('n') * pl.col('n_c')).alias('contacts'))
            .group_by(pl.col('age').alias('part_age'), pl.col('age_c').alias('cnt_age'))
            .agg(pl.col('contacts').sum()))


def dwelling_points(buildings_path: str, dwellings: pl.DataFrame) -> pl.DataFrame:
    """Dwelling -> building coordinate (Lambert-93), for the dwellings in `dwellings`."""
    scan = (pl.scan_parquet(buildings_path) if buildings_path.endswith('.parquet')
            else pl.scan_csv(buildings_path, infer_schema_length=0))
    coords = (scan.select(pl.col('reference').cast(pl.Utf8), pl.col('coordinate').cast(pl.Utf8))
              .filter(pl.col('reference').str.starts_with('HH_'))
              .collect())
    xy = coords['coordinate'].str.extract_groups(r'POINT \(([-\d.eE+]+) ([-\d.eE+]+)\)')
    coords = coords.select('reference',
                           xy.struct.field('1').cast(pl.Float64).alias('x'),
                           xy.struct.field('2').cast(pl.Float64).alias('y'))
    return dwellings.join(coords, left_on='dwelling_id', right_on='reference', how='left')


def idf_area_counts(points: pl.DataFrame, areas: gpd.GeoDataFrame) -> pl.DataFrame:
    located = points.filter(pl.col('x').is_not_null())
    gdf = gpd.GeoDataFrame({'n': located['n'].to_numpy()},
                           geometry=gpd.points_from_xy(located['x'].to_numpy(), located['y'].to_numpy()),
                           crs=CRS_FRANCE)
    joined = gpd.sjoin(gdf, areas[['census_tract_ID', 'geometry']], predicate='within', how='inner')
    return (pl.from_pandas(joined[['census_tract_ID', 'n']])
            .group_by('census_tract_ID').agg(pl.col('n').sum().alias('population_synth')))


def prepare(ground_truth_dir: str, synthpop_dir: str, files: dict, logger) -> dict:
    idf_deps = sorted(IDF_DEPARTMENTS & set(files))
    buildings = find_files(synthpop_dir, BUILDINGS_FILE_RE, 'buildings') if idf_deps else {}
    missing = [d for d in idf_deps if d not in buildings]
    if missing:
        logger.warning(f'No buildings_<dep> file for Ile-de-France département(s) {", ".join(missing)} under '
                       f'{synthpop_dir}: unzip buildings_france.zip there too. The Paris map is skipped.')
    with_area = bool(idf_deps) and not missing
    areas = None
    if with_area:
        areas = gpd.read_file(gt_path(ground_truth_dir, COUNTRY, 'census', AREA_GT)).to_crs(CRS_FRANCE)
    return {'buildings': buildings, 'areas': areas, 'with_area': with_area}


def aggregate(code: str, path: str, ctx: dict, logger) -> dict:
    pop = load_department(path)
    pop_c = pop.with_columns(pl.col('age').clip(upper_bound=MAX_AGE_CONTACTS))
    area = None
    if ctx['with_area'] and code in IDF_DEPARTMENTS:
        dwellings = pop.group_by('dwelling_id').agg(pl.len().alias('n'))
        points = dwelling_points(ctx['buildings'][code], dwellings)
        n_missing = points['x'].null_count()
        if n_missing:
            logger.warning(f'Département {code}: {n_missing:,} dwellings without a building coordinate.')
        area = idf_area_counts(points, ctx['areas'])
    return {
        'n_agents': pop.height,
        'age': pop.group_by('age', 'sex').agg(pl.len().alias('count')),
        'household': (pop.filter(pl.col('household_type') != EXCLUDED_HOUSEHOLD_TYPE)
                      .group_by('dwelling_id').agg(pl.len().clip(upper_bound=MAX_HOUSEHOLD_SIZE).alias('size'))
                      .group_by('size').agg(pl.len().alias('count'))),
        'region': pop.group_by(pl.col('code').str.slice(0, 2).alias('REGION')).agg(pl.len().alias('count')),
        'od': flux_counts(pop),
        'contacts': contact_counts(pop_c),
        'contacts_age': pop_c.group_by('age', 'sex').agg(pl.len().alias('count')),
        'area': area,
    }


def finalize(parts: dict, ctx: dict, logger) -> dict:
    hh = sum_by(parts['household'], ['size'], 'count').with_columns(
        pl.when(pl.col('size') >= MAX_HOUSEHOLD_SIZE).then(pl.lit(f'{MAX_HOUSEHOLD_SIZE}+'))
        .otherwise(pl.col('size').cast(pl.Utf8)).alias('size'))
    part_count = sum_by(parts['contacts_age'], ['age'], 'count').rename({'age': 'part_age', 'count': 'part_count'})
    grid = part_count.select('part_age').join(part_count.select(pl.col('part_age').alias('cnt_age')), how='cross')
    contacts = (grid.join(sum_by(parts['contacts'], ['part_age', 'cnt_age'], 'contacts'),
                          on=['part_age', 'cnt_age'], how='left')
                .with_columns(pl.col('contacts').fill_null(0).cast(pl.Float64))
                .join(part_count, on='part_age', how='left')
                .sort('part_age', 'cnt_age'))
    return {
        'age': sum_by(parts['age'], ['age', 'sex'], 'count').select('age', 'sex', 'count'),
        'household': order_sizes(hh),
        'region': sum_by(parts['region'], ['REGION'], 'count'),
        'od': sum_by(parts['od'], ['origin_ID', 'dest_ID', 'activity_type'], 'n'),
        'contacts': contacts,
        'area': pl.concat(parts['area']) if parts.get('area') else None,
    }


def load_flux_gt(ground_truth_dir: str) -> pl.DataFrame:
    return pl.read_parquet(gt_path(ground_truth_dir, COUNTRY, 'mobility', 'fra_flux_gt.parquet')).select(
        'origin_ID', 'dest_ID', 'activity_type', 'probability_gt')
