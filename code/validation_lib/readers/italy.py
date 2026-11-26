"""Italy: one <province>_synth_pop.parquet per province (population_italy.zip).

Columns used: SEZ21_ID, dwelling_id, age, sex, activity_type, building_id.
Definitions (from the Italy validation package, itself from SiestaWP14/code/validation/
generate_synth_vs_real_comparison_datasets.py):

  age, sex          sex 0 = M, 1 = F; single-year synthetic ages
  household size    one household = one dwelling_id; sizes 1..5 and 6+
  OD flux           commuters = agents whose activity_type is in FLUX_ACTIVITY_TYPES (workers
                    ms_01..ms_06 and university students); origin = home municipality (first 6
                    digits of the 13-digit SEZ21_ID), destination = municipality of building_id
  province counts   municipality -> province via census/ita_municipality_province.csv
                    (agents in municipalities missing from it go to REGION 0)
  contacts          household contact matrix on ISTAT 5-year bands (75+ = last band):
                    contacts(a, b) = ordered pairs of distinct household members with ages in
                    bands a and b; part_count = people in band a
  Rome area         synthetic residents per census tract of PRO_COM 058091
"""
import itertools
import re

import numpy as np
import polars as pl

from ..datasets import find_files, gt_path, household_size_labels, order_sizes, select_subset, sum_by
from ..countries import COUNTRIES
from ..log_utils import read_dataframe

COUNTRY = COUNTRIES['italy']
POPULATION_FILES = '<province>_synth_pop.parquet'
POP_FILE_RE = re.compile(r'(\d+)_synth_pop\.parquet')
SYNTH_COLUMNS = ['SEZ21_ID', 'dwelling_id', 'age', 'sex', 'activity_type', 'building_id']
FLUX_ACTIVITY_TYPES = ['ms_01', 'ms_02', 'ms_03', 'ms_04', 'ms_05', 'ms_06', 'university']
FLUX_MERGE = 'full'
ROME_PROCOM = '058091'
AREA_GT = 'ita_area_real_rome.geojson'
UNMATCHED_REGION = 0
UNMATCHED_DEN = 'Unknown (no geo/province match)'


def find_population_files(synthpop_dir: str, subset: list[str] | None) -> dict[str, str]:
    files = find_files(synthpop_dir, POP_FILE_RE, 'province')
    return select_subset(files, subset, lambda s: f'{int(s):03d}', 'Province(s)')


def _procom_from_sez(col: str) -> pl.Expr:
    """First 6 digits of a zero-padded-to-13 SEZ21_ID-like column."""
    return pl.col(col).cast(pl.String).str.zfill(13).str.slice(0, 6)


def _procom_from_building_id(col: str = 'building_id') -> pl.Expr:
    """Same as _procom_from_sez but for building_id, which may carry a
    '_<ATECOSEZ>_<seq>' suffix (split off before zero-padding/slicing)."""
    return pl.col(col).str.split('_').list.first().str.zfill(13).str.slice(0, 6)


def build_contacts_synth(synth_df: pl.DataFrame) -> pl.DataFrame:
    hh_df = synth_df.select(['dwelling_id', 'age']).with_columns(
        pl.when(pl.col('age') >= 75).then(pl.lit(75))
        .otherwise((pl.col('age') // 5) * 5)
        .alias('lower_age_limit')
    )
    age_set = sorted(hh_df['lower_age_limit'].unique().to_list())
    age_df = (hh_df.group_by('lower_age_limit').agg(pl.len().alias('part_count'))
              .rename({'lower_age_limit': 'part_age'}))
    compositions = (
        hh_df.sort('lower_age_limit')
        .group_by('dwelling_id')
        .agg(household_type=pl.col('lower_age_limit'))
        .group_by('household_type')
        .agg(pl.len())
    )
    age_idx = {(a, b): i for i, (a, b) in enumerate(itertools.product(age_set, age_set))}
    R = np.zeros(len(age_idx))
    for hh, count in zip(compositions['household_type'].to_list(), compositions['len'].to_list()):
        if len(hh) < 2:
            continue
        for i, j in itertools.permutations(range(len(hh)), 2):
            R[age_idx[(hh[i], hh[j])]] += count
    pairs = list(age_idx.keys())
    contacts_df = pl.DataFrame({'part_age': [p[0] for p in pairs], 'cnt_age': [p[1] for p in pairs], 'contacts': R})
    out = contacts_df.join(age_df, on='part_age', how='left')
    return out.select(['part_age', 'cnt_age', 'contacts', 'part_count']).sort(['part_age', 'cnt_age'])


def prepare(ground_truth_dir: str, synthpop_dir: str, files: dict, logger) -> dict:
    lookup = read_dataframe(gt_path(ground_truth_dir, COUNTRY, 'census', 'ita_municipality_province.csv'),
                            logger=logger, schema_overrides={'procom': pl.Utf8})
    return {'province_lookup': lookup}


def aggregate(code: str, path: str, ctx: dict, logger) -> dict:
    df = pl.read_parquet(path, columns=SYNTH_COLUMNS)
    contacts = build_contacts_synth(df)
    return {
        'n_agents': df.height,
        'age': df.group_by('age', 'sex').agg(pl.len().alias('count')),
        'household': household_size_labels(df.group_by('dwelling_id').agg(pl.len().alias('size'))),
        'od': (df.filter(pl.col('activity_type').is_in(FLUX_ACTIVITY_TYPES))
               .with_columns(_procom_from_sez('SEZ21_ID').alias('origin_ID'),
                             _procom_from_building_id('building_id').alias('dest_ID'))
               .group_by('origin_ID', 'dest_ID', 'activity_type').agg(pl.len().alias('n'))),
        'region': (df.with_columns(_procom_from_sez('SEZ21_ID').alias('procom'))
                   .join(ctx['province_lookup'], on='procom', how='left')
                   .group_by('REGION', 'den').agg(pl.len().alias('count'))),
        'contacts': contacts.select('part_age', 'cnt_age', 'contacts'),
        'part_count': contacts.select('part_age', 'part_count').unique(),
        'area': (df.filter(_procom_from_sez('SEZ21_ID') == ROME_PROCOM)
                 .group_by(pl.col('SEZ21_ID').cast(pl.Int64).alias('census_tract_ID'))
                 .agg(pl.len().alias('population_synth'))),
    }


def finalize(parts: dict, ctx: dict, logger) -> dict:
    region = sum_by(parts['region'], ['REGION', 'den']).select('REGION', 'count', 'den')
    n_unmatched = region.filter(pl.col('REGION').is_null())['count'].sum() or 0
    if n_unmatched:
        logger.warning(f'{n_unmatched:,} agents are in municipalities absent from ita_municipality_province.csv: '
                       f'grouped under REGION={UNMATCHED_REGION} ("{UNMATCHED_DEN}").')
    region = region.with_columns(pl.col('REGION').fill_null(UNMATCHED_REGION),
                                 pl.col('den').fill_null(UNMATCHED_DEN)).sort('REGION')
    contacts = sum_by(parts['contacts'], ['part_age', 'cnt_age'], value='contacts').join(
        sum_by(parts['part_count'], ['part_age'], value='part_count'), on='part_age', how='left', validate='m:1')
    return {
        'age': sum_by(parts['age'], ['sex', 'age']).select('age', 'sex', 'count'),
        'household': order_sizes(sum_by(parts['household'], ['size'])),
        'region': region,
        'od': sum_by(parts['od'], ['origin_ID', 'dest_ID', 'activity_type'], value='n'),
        'contacts': contacts,
        'area': pl.concat(parts['area']),
    }


def load_flux_gt(ground_truth_dir: str) -> pl.DataFrame:
    gt = pl.read_parquet(gt_path(ground_truth_dir, COUNTRY, 'mobility', 'ita_od_probability.parquet'))
    return (gt.filter(pl.col('activity_type').is_in(FLUX_ACTIVITY_TYPES))
            .select('origin_ID', 'dest_ID', 'activity_type', 'probability_gt'))
