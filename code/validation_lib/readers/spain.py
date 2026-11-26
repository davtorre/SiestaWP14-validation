"""Spain: one province_<code>_population.parquet per province (population_spain.zip).
The 2026-11 CSV export (province_<code>_population.csv) is read too.

Columns used: CUSEC, dwelling_id, household_type, age, sex, cell_group, cell_dest, sector.
Definitions (from SiestaWP14/code/validation/build_spain_validation_datasets.py, validated on the
2026-11-19 run):

  age, sex          sex 0 = male, 1 = female; ages top-coded at 100 (as the ground truth)
  household         one consecutive run of rows with the same (dwelling_id, household_type): the
                    files list each household's members contiguously, person_id 1..n. Sizes 1..5
                    and 6+. The real side is a survey sample, so only the shares are comparable.
  OD flux           commuters = agents with a sector (= activity 0, workers): this subset
                    reproduces the ground-truth self-flow, while every other agent stays in its
                    own cell. origin_ID = cell_group, dest_ID = cell_dest (GT cell codes, e.g.
                    '059M'); activity_type 'work'. Zero-flow GT routes are kept.
  provinces         INE province code from the file name (1..50)
  contacts          household contact matrix on 5-year bands (75+), as for Italy, with the
                    household defined above
  Madrid area       synthetic residents per census section (CUSEC) of municipality 28079
"""
import re

import polars as pl

from ..countries import COUNTRIES
from ..datasets import find_files, gt_path, household_size_labels, order_sizes, select_subset, sum_by
from .italy import build_contacts_synth

COUNTRY = COUNTRIES['spain']
POPULATION_FILES = 'province_<code>_population.parquet'
POP_FILE_RE = re.compile(r'province_(\d+)_population\.(?:parquet|csv)')
COLUMNS = ['CUSEC', 'dwelling_id', 'household_type', 'age', 'sex', 'cell_group', 'cell_dest', 'sector']
FLUX_MERGE = 'full'
FLUX_ACTIVITY = 'work'
AREA_GT = 'spa_area_real_madrid.geojson'
MADRID_CITY = '28079'
MAX_AGE = 100


def find_population_files(synthpop_dir: str, subset: list[str] | None) -> dict[str, str]:
    files = find_files(synthpop_dir, POP_FILE_RE, 'province')
    return select_subset(files, subset, lambda s: f'{int(s):02d}', 'Province(s)')


def load_province(path: str) -> pl.DataFrame:
    """One province with a household id 'hh' (unique within the file)."""
    overrides = {'CUSEC': pl.Utf8, 'dwelling_id': pl.Utf8, 'cell_group': pl.Utf8, 'cell_dest': pl.Utf8,
                 'sector': pl.Float64}
    if path.endswith('.parquet'):
        d = pl.read_parquet(path, columns=COLUMNS).with_columns(
            [pl.col(c).cast(t) for c, t in overrides.items()])
    else:
        d = pl.read_csv(path, columns=COLUMNS, schema_overrides=overrides)
    new_hh = ((pl.col('dwelling_id') != pl.col('dwelling_id').shift(1))
              | (pl.col('household_type') != pl.col('household_type').shift(1))).fill_null(True)
    return d.with_columns(new_hh.cum_sum().alias('hh'),
                          pl.col('CUSEC').str.zfill(10),
                          pl.col('age').cast(pl.Int64).clip(upper_bound=MAX_AGE),
                          pl.col('sex').cast(pl.Int64))


def prepare(ground_truth_dir: str, synthpop_dir: str, files: dict, logger) -> dict:
    return {}


def aggregate(code: str, path: str, ctx: dict, logger) -> dict:
    d = load_province(path)
    n_no_cusec = d['CUSEC'].null_count()
    if n_no_cusec:
        logger.warning(f'Province {code}: {n_no_cusec:,} agents without CUSEC.')
    contacts = build_contacts_synth(d.select(pl.col('hh').cast(pl.Utf8).alias('dwelling_id'), 'age'))
    return {
        'n_agents': d.height,
        'age': d.group_by('age', 'sex').agg(pl.len().alias('count')),
        'household': household_size_labels(d.group_by('hh').agg(pl.len().alias('size'))),
        'region': pl.DataFrame({'REGION': [int(code)], 'count': [d.height]}),
        'od': (d.filter(pl.col('sector').is_not_null())
               .group_by(pl.col('cell_group').alias('origin_ID'), pl.col('cell_dest').alias('dest_ID'))
               .agg(pl.len().alias('n')).with_columns(pl.lit(FLUX_ACTIVITY).alias('activity_type'))),
        'contacts': contacts.select('part_age', 'cnt_age', 'contacts'),
        'part_count': contacts.select('part_age', 'part_count').unique(),
        'area': (d.filter(pl.col('CUSEC').str.starts_with(MADRID_CITY))
                 .group_by('CUSEC').agg(pl.len().alias('population_synth'))),
    }


def finalize(parts: dict, ctx: dict, logger) -> dict:
    contacts = sum_by(parts['contacts'], ['part_age', 'cnt_age'], value='contacts').join(
        sum_by(parts['part_count'], ['part_age'], value='part_count'), on='part_age', how='left', validate='m:1')
    return {
        'age': sum_by(parts['age'], ['age', 'sex']).select('age', 'sex', 'count'),
        'household': order_sizes(sum_by(parts['household'], ['size'])),
        'region': sum_by(parts['region'], ['REGION']),
        'od': sum_by(parts['od'], ['origin_ID', 'dest_ID', 'activity_type'], value='n'),
        'contacts': contacts,
        'area': pl.concat(parts['area']),
    }


def load_flux_gt(ground_truth_dir: str) -> pl.DataFrame:
    gt = pl.read_parquet(gt_path(ground_truth_dir, COUNTRY, 'mobility', 'spa_flux_gt.parquet'))
    return gt.with_columns(pl.lit(FLUX_ACTIVITY).alias('activity_type')).select(
        'origin_ID', 'dest_ID', 'activity_type', 'probability_gt')
