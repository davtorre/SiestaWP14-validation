"""Synth-vs-real comparison datasets: the country-independent part.

A country reader (readers/<country>.py) turns one population file into additive
aggregates; this module loops over the files, sums the aggregates, merges them with
the ground truth and writes the datasets that the figure step reads back:

    <id>_age_pyramid_{synth,real}.csv     age, sex, count            (sex 0 = male, 1 = female)
    <id>_household_{synth,real}.csv       size (1..5, 6+), count
    <id>_region_count_{synth,real}.csv    REGION, count[, den]
    <id>_flux.csv                         origin_ID, dest_ID, activity_type, frequency_synth,
                                          probability_gt, origin_size
    <id>_contacts_synth.csv               part_age, cnt_age, contacts, part_count
    <id>_area_error.geojson               <area key>, population_real, population_synth,
                                          area_km2, density_real, density_synth, geometry
"""
import glob
import importlib
import os
import re
from collections import defaultdict

import geopandas as gpd
import polars as pl

from .countries import Country
from .log_utils import Yapper, read_dataframe, save_dataframe

SIZE_LABELS = ['1', '2', '3', '4', '5', '6+']
FLUX_KEY = ['origin_ID', 'dest_ID', 'activity_type']
FLUX_COLUMNS = ['origin_ID', 'dest_ID', 'activity_type', 'frequency_synth', 'probability_gt', 'origin_size']
IGNORED_DIRS = {'__MACOSX'}


# ─────────────────────────────────────────────────────────────────────────────
# File discovery
# ─────────────────────────────────────────────────────────────────────────────
def find_files(root: str, pattern: re.Pattern, what: str) -> dict[str, str]:
    """{code: path} of every file under root whose name matches pattern (group 1 = code).
    Searched recursively, so root may be the unzipped folder itself or its parent.
    Two files with the same name (e.g. a folder unzipped twice) are an error."""
    if not os.path.isdir(root):
        raise FileNotFoundError(f'Synthetic population folder not found: {root}')
    found: dict[str, list[str]] = defaultdict(list)
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in IGNORED_DIRS and not d.startswith('.'))
        for name in filenames:
            m = pattern.fullmatch(name)
            if m and not name.startswith('._'):
                found[m.group(1)].append(os.path.join(dirpath, name))
    duplicated = {code: paths for code, paths in found.items() if len(paths) > 1}
    if duplicated:
        folders = sorted({os.path.dirname(p) for paths in duplicated.values() for p in paths})
        raise ValueError(f'{len(duplicated)} {what} file(s) found more than once under {root}, in:\n  '
                         + '\n  '.join(folders) + '\nKeep one copy of each file.')
    return {code: paths[0] for code, paths in sorted(found.items())}


def select_subset(files: dict[str, str], subset: list[str] | None, normalise, what: str) -> dict[str, str]:
    if not subset:
        return files
    wanted = {normalise(s) for s in subset}
    missing = wanted - set(files)
    if missing:
        raise ValueError(f'{what} not found in the synthetic population: {", ".join(sorted(missing))}')
    return {code: path for code, path in files.items() if code in wanted}


# ─────────────────────────────────────────────────────────────────────────────
# Shared aggregation helpers
# ─────────────────────────────────────────────────────────────────────────────
def sum_by(frames: list[pl.DataFrame], keys: list[str], value: str = 'count') -> pl.DataFrame:
    return pl.concat(frames).group_by(keys).agg(pl.col(value).sum()).sort(keys)


def household_size_labels(sizes: pl.DataFrame) -> pl.DataFrame:
    """sizes: one row per household with its 'size' -> size (1..5, 6+), count, in SIZE_LABELS order."""
    counts = (sizes.with_columns(pl.when(pl.col('size') >= 6).then(pl.lit('6+'))
                                 .otherwise(pl.col('size').cast(pl.Utf8)).alias('size'))
              .group_by('size').agg(pl.len().alias('count')))
    return order_sizes(counts)


def order_sizes(counts: pl.DataFrame) -> pl.DataFrame:
    order = pl.DataFrame({'size': SIZE_LABELS, '_ord': list(range(len(SIZE_LABELS)))})
    return (counts.join(order, on='size', how='right').with_columns(pl.col('count').fill_null(0))
            .sort('_ord').select('size', 'count'))


# ─────────────────────────────────────────────────────────────────────────────
# Merging with the ground truth
# ─────────────────────────────────────────────────────────────────────────────
def merge_flux(od_counts: pl.DataFrame, gt: pl.DataFrame, how: str, logger) -> pl.DataFrame:
    """od_counts: origin_ID, dest_ID, activity_type, n. gt: origin_ID, dest_ID, activity_type, probability_gt.

    how='full'        ground-truth routes no synthetic agent travelled are kept (frequency_synth = 0);
                      synthetic routes without GT get probability_gt = 0 (Italy, Spain)
    how='synth_only'  synthetic routes only; probability_gt is empty where the GT has no such route (France)
    """
    origin_totals = od_counts.group_by('origin_ID', 'activity_type').agg(pl.col('n').sum().alias('origin_size'))
    synth = (od_counts.join(origin_totals, on=['origin_ID', 'activity_type'])
             .with_columns((pl.col('n') / pl.col('origin_size')).alias('frequency_synth'))
             .select(*FLUX_KEY, 'frequency_synth'))

    sums = gt.group_by('origin_ID', 'activity_type').agg(pl.col('probability_gt').sum().alias('s'))
    n_bad = sums.filter((pl.col('s') - 1.0).abs() > 1e-6).height
    if n_bad:
        logger.warning(f'{n_bad:,} of {sums.height:,} (origin, activity_type) groups of the ground-truth OD '
                       f'matrix do not sum to 1.')
    else:
        logger.info('Ground-truth OD probabilities sum to 1 per (origin, activity_type).')

    if how == 'full':
        # origin_size is re-attached per origin rather than carried through the join: a zero-flow
        # route still has its origin's synthetic commuters
        flux = (synth.join(gt, on=FLUX_KEY, how='full', coalesce=True)
                .join(origin_totals, on=['origin_ID', 'activity_type'], how='left')
                .with_columns(pl.col('frequency_synth').fill_null(0.0), pl.col('probability_gt').fill_null(0.0),
                              pl.col('origin_size').fill_null(0)))
    elif how == 'synth_only':
        flux = (synth.join(gt, on=FLUX_KEY, how='left')
                .join(origin_totals, on=['origin_ID', 'activity_type'], how='left'))
        n_no_gt = flux['probability_gt'].null_count()
        logger.info(f'Flux: {flux.height:,} synthetic routes, {n_no_gt:,} ({n_no_gt / max(flux.height, 1):.2%}) '
                    f'without a ground-truth probability.')
    else:
        raise ValueError(f'Unknown flux merge "{how}"')
    return flux.select(FLUX_COLUMNS).sort('origin_ID', 'activity_type', 'dest_ID')


def merge_area(area_synth: pl.DataFrame, area_gt_path: str, country: Country, logger) -> gpd.GeoDataFrame:
    """area_synth: <area_key>, population_synth. Every GT area is kept (0 synthetic residents if none)."""
    key = country.area_key
    gdf = gpd.read_file(area_gt_path)
    logger.info(f'Area ground truth read from {area_gt_path} ({len(gdf):,} areas, {gdf.crs}).')
    if gdf.crs is None:
        gdf = gdf.set_crs(epsg=country.area_crs)
    elif gdf.crs.to_epsg() != country.area_crs:
        raise ValueError(f'{area_gt_path} is in {gdf.crs}, expected EPSG:{country.area_crs}.')
    synth = (area_synth.with_columns(pl.col(key).cast(pl.Utf8))
             .group_by(key).agg(pl.col('population_synth').sum()))
    gt_keys = gdf[key].astype(str)
    n_outside = int(synth.filter(~pl.col(key).is_in(gt_keys.tolist()))['population_synth'].sum() or 0)
    if n_outside:
        logger.warning(f'{n_outside:,} synthetic residents of the city live in areas absent from the GT geometry.')
    counts = dict(zip(synth[key].to_list(), synth['population_synth'].to_list()))
    gdf['population_synth'] = gt_keys.map(counts).fillna(0).astype('int64')
    gdf['population_real'] = gdf['population_real'].astype('int64')
    gdf['area_km2'] = gdf.geometry.area / 1e6
    gdf['density_real'] = gdf['population_real'] / gdf['area_km2']
    gdf['density_synth'] = gdf['population_synth'] / gdf['area_km2']
    return gdf[[key, 'population_real', 'population_synth', 'area_km2', 'density_real', 'density_synth', 'geometry']]


# ─────────────────────────────────────────────────────────────────────────────
# Dataset files
# ─────────────────────────────────────────────────────────────────────────────
def save(df: pl.DataFrame, path: str, logger) -> None:
    if save_dataframe(df, path, logger=logger) != 0:
        raise OSError(f'Could not write {path}')


def dataset_path(datasets_dir: str, country: Country, stem: str, ext: str = 'csv') -> str:
    return os.path.join(datasets_dir, f'{country.id}_{stem}.{ext}')


def gt_path(ground_truth_dir: str, country: Country, *parts: str) -> str:
    return os.path.join(ground_truth_dir, country.key, *parts)


def read_real_census(ground_truth_dir: str, country: Country, logger) -> dict:
    census = lambda stem: gt_path(ground_truth_dir, country, 'census', f'{country.id}_{stem}.csv')
    return {
        'age_real': read_dataframe(census('age_pyramid_real'), logger=logger),
        'hh_real': read_dataframe(census('household_real'), logger=logger, schema_overrides={'size': pl.Utf8}),
        'region_real': read_dataframe(census('region_count_real'), logger=logger,
                                      schema_overrides={'REGION': country.region_dtype}),
    }


def build_datasets(country: Country, ground_truth_dir: str, synthpop_dir: str, datasets_dir: str, logger,
                   subset: list[str] | None = None) -> None:
    reader = importlib.import_module(f'validation_lib.readers.{country.key}')
    os.makedirs(datasets_dir, exist_ok=True)
    out = lambda stem, ext='csv': dataset_path(datasets_dir, country, stem, ext)
    yapper = Yapper(logger=logger)

    files = reader.find_population_files(synthpop_dir, subset)
    if not files:
        raise FileNotFoundError(f'No {reader.POPULATION_FILES} file under {synthpop_dir}.')
    logger.info(f'{len(files)} population file(s) found under {synthpop_dir}.')
    if subset:
        logger.warning(f'Subset run ({", ".join(files)}): the ground truth still covers the whole country, '
                       f'so the errors are not meaningful.')

    yapper.start('Loading the ground truth needed by the aggregation...')
    ctx = reader.prepare(ground_truth_dir, synthpop_dir, files, logger)
    yapper.end('Ground truth loaded.')

    parts = defaultdict(list)
    n_agents = 0
    step = Yapper(logger=logger)
    for i, (code, path) in enumerate(files.items(), start=1):
        step.start(f'[{i}/{len(files)}] {os.path.basename(path)}...')
        agg = reader.aggregate(code, path, ctx, logger)
        n_agents += agg.pop('n_agents')
        for k, v in agg.items():
            if v is not None:
                parts[k].append(v)
        step.end(f'[{i}/{len(files)}] {os.path.basename(path)} aggregated.')
    logger.info(f'{n_agents:,} synthetic agents aggregated from {len(files)} file(s).')

    yapper.start('Merging with the ground truth and writing the datasets...')
    synth = reader.finalize(parts, ctx, logger)
    real = read_real_census(ground_truth_dir, country, logger)
    for df, stem in ((synth['age'], 'age_pyramid_synth'), (real['age_real'], 'age_pyramid_real'),
                     (synth['household'], 'household_synth'), (real['hh_real'], 'household_real'),
                     (synth['region'], 'region_count_synth'), (real['region_real'], 'region_count_real'),
                     (synth['contacts'], 'contacts_synth')):
        save(df, out(stem), logger)

    flux = merge_flux(synth['od'], reader.load_flux_gt(ground_truth_dir), reader.FLUX_MERGE, logger)
    save(flux, out('flux'), logger)

    if synth.get('area') is not None:
        area = merge_area(synth['area'], gt_path(ground_truth_dir, country, 'census', reader.AREA_GT), country,
                          logger)
        path = out('area_error', 'geojson')
        if os.path.exists(path):
            os.remove(path)
        area.to_file(path, driver='GeoJSON')
        logger.info(f'Area dataset written to {path} ({len(area):,} areas, '
                    f'{int(area["population_synth"].sum()):,} synthetic residents).')
    else:
        logger.warning('No city-area data: the population error map will be skipped.')
    yapper.end(f'Datasets written to {datasets_dir}.')


def load_datasets(country: Country, datasets_dir: str, logger) -> dict:
    """Read the datasets written by build_datasets back, with the types the figures expect."""
    path = lambda stem, ext='csv': dataset_path(datasets_dir, country, stem, ext)
    read = lambda stem, **kw: read_dataframe(path(stem), logger=logger, **kw)
    region = {'REGION': country.region_dtype}
    data = {
        'age_synth': read('age_pyramid_synth'),
        'age_real': read('age_pyramid_real'),
        'hh_synth': read('household_synth', schema_overrides={'size': pl.Utf8}),
        'hh_real': read('household_real', schema_overrides={'size': pl.Utf8}),
        'region_synth': read('region_count_synth', schema_overrides=region),
        'region_real': read('region_count_real', schema_overrides=region),
        'flux': read('flux', schema_overrides={'origin_ID': pl.Utf8, 'dest_ID': pl.Utf8, 'activity_type': pl.Utf8,
                                               'frequency_synth': pl.Float64, 'probability_gt': pl.Float64}),
        'contacts': read('contacts_synth', schema_overrides={'contacts': pl.Float64}),
        'area': None,
    }
    area = path('area_error', 'geojson')
    if os.path.exists(area):
        data['area'] = gpd.read_file(area)
        logger.info(f'Area dataset read from {area} ({len(data["area"]):,} areas).')
    return data
