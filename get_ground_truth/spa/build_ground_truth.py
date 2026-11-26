#!/usr/bin/env python3
"""
build_ground_truth.py — build the INE part of ground_truth/spain/ from the files that
download_ine.py fetched.

Port of the Spanish synthetic population author's notebook get_ground_truth/spa_raw/download_preprocess_datasets_Spain.ipynb
(real columns only) followed by the Spain step of code/prepare_ground_truth.py.

    output (in OUTPUT_DIR)                    from                       content
    census/spa_age_pyramid_real.csv           ine_68520.csv              age (0..100, 100 = 100+), sex (0 = M,
                                                                         1 = F), count; 1 Jan 2025, Spain
                                                                         minus Ceuta and Melilla
    census/spa_household_real.csv             ech_datos_2020.zip         size (1..5, 6+), count: UNWEIGHTED
                                                                         ECH 2020 sample households (only the
                                                                         shares are comparable)
    census/spa_region_count_real.csv          ine_65031.csv              REGION (province code), count, den
                                                                         (name); 2025, 50 provinces
    census/spa_area_real_madrid.geojson       ine_65031.csv +            CUSEC, area_km2, population_real,
                                              seccionado_2026.zip        geometry (EPSG:32629); Madrid city
    mobility/spa_flux_gt.parquet              movilidad_cotidiana_...    origin_ID, dest_ID, probability_gt:
                                                                         share of the residents of each
                                                                         mobility area found in each area
                                                                         (Jun, Sep, Oct, Nov 2021, all days)
    geography/spa_reg_shape.{shp,...}         seccionado_2026.zip +      COD_PROV, NAME, province polygons
                                              ine_65031.csv              (WGS84), Ceuta and Melilla excluded

contact_matrices/ is not INE data and is not touched.

Usage
-----
    python3 build_ground_truth.py [--download-dir DIR] [--output-dir DIR] [--only STEP ...]
"""
import argparse
import datetime
import io
import os
import re
import tempfile
import unicodedata
import zipfile

import geopandas as gpd
import polars as pl
from shapely.ops import unary_union

HERE = os.path.dirname(os.path.abspath(__file__))
VALIDATION_ROOT = os.path.dirname(os.path.dirname(HERE))
DEFAULT_DOWNLOAD_DIR = os.path.join(HERE, 'downloads')
DEFAULT_OUTPUT_DIR = os.path.join(VALIDATION_ROOT, 'ground_truth', 'spain')

YEAR = '2025'                      # reference year of the population tables
CEUTA_MELILLA = {'51', '52'}       # province codes, excluded everywhere
MADRID_CITY = '28079'              # INE municipality code (CPRO + CMUN)
AREA_CRS = 32629                   # CRS of the Madrid map (countries.py: area_crs)

# Mobility: tables 1.3 (origin-destination flows of more than 15 people) of these months
MOBILITY_YEAR = 2021
MOBILITY_MONTHS = {6, 9, 10, 11}
MOBILITY_KEYWORDS = ('tabla 1.3', 'flujos origen-destino')
MOBILITY_EXCLUDED = {               # Ceuta and Melilla mobility areas
    '01CE', '02CE', '03CE', '04CE', '05CE', '06CE',
    '01ME', '02ME', '03ME', '04ME', '05ME', '06ME', '07ME',
}
MOBILITY_SPECIAL_DEST = {'OFF', 'SIN'}   # abroad / unknown destination

STEPS = ('age', 'household', 'population', 'flux')


def log(msg: str) -> None:
    print(f'[build_ground_truth] {msg}', flush=True)


OUT_ROOT = DEFAULT_OUTPUT_DIR   # set in main(); log paths are relative to it


def rel(path: str) -> str:
    return os.path.relpath(path, OUT_ROOT)


def norm(text) -> str:
    """Lowercase, accents stripped: robust comparison of INE labels."""
    text = unicodedata.normalize('NFKD', str(text))
    return ''.join(c for c in text if not unicodedata.combining(c)).lower().strip()


def read_ine_csv(path: str) -> pl.DataFrame:
    """INEbase CSV export: ';'-separated, every column read as a stripped string ('' -> null)."""
    with open(path, 'rb') as fh:
        data = fh.read()
    for enc in ('utf-8-sig', 'latin-1'):
        try:
            text = data.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    header = text.split('\n', 1)[0]
    sep = max([';', '\t', ','], key=header.count)
    df = pl.read_csv(io.StringIO(text), separator=sep, infer_schema=False)
    df = df.rename({c: c.strip() for c in df.columns})
    return df.with_columns(pl.all().str.strip_chars().replace('', None))


def ine_int(col: str) -> pl.Expr:
    """'49.128.297' -> 49128297 (dots are thousand separators); missing / '..' -> null."""
    c = pl.col(col)
    ok = c.str.contains(r'^\d{1,3}(\.\d{3})*$')
    return pl.when(ok).then(c.str.replace_all('.', '', literal=True).cast(pl.Int64)).otherwise(None)


def check_ine_numbers(df: pl.DataFrame, col: str, label: str) -> None:
    bad = df.filter(pl.col(col).is_not_null() & ~pl.col(col).str.contains(r'^\d{1,3}(\.\d{3})*$'))
    if bad.height:
        vals = bad[col].unique().head(10).to_list()
        log(f'  {label}: {bad.height:,} values that are not integers, read as missing: {vals}')


def write_csv(df: pl.DataFrame, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.write_csv(path)
    log(f'  {rel(path)}: {df.height:,} rows')


def find_member(zf: zipfile.ZipFile, pattern: str) -> str | None:
    """First member whose normalized path matches the regex pattern."""
    for name in zf.namelist():
        if re.search(pattern, norm(name.replace('\\', '/'))):
            return name
    return None


# ── 1. Age pyramid ────────────────────────────────────────────────────────────
def build_age(download_dir: str, out: str) -> pl.DataFrame:
    src = os.path.join(download_dir, 'ine_68520.csv')
    log(f'Age pyramid <- {src}')
    raw = read_ine_csv(src)
    ccaa, prov = 'Comunidades y Ciudades Autónomas', 'Provincias'
    d = raw.filter((pl.col('Periodo') == YEAR) & (pl.col('Lugar de nacimiento') == 'Total')
                   & pl.col('Sexo').is_in(['Hombres', 'Mujeres']))
    check_ine_numbers(d, 'Total', 'ine_68520.csv')
    d = d.with_columns(
        pl.col('Sexo').replace_strict({'Hombres': 0, 'Mujeres': 1}, return_dtype=pl.Int64).alias('sex'),
        # '0 años', '1 año', ..., '100 y más años' -> 0..100; 'Todas las edades' -> null
        pl.col('Edad').str.extract(r'^(\d+)\s*(?:años?|y más años)$').cast(pl.Int64).alias('age'),
        ine_int('Total').alias('count'),
    ).filter(pl.col('age').is_not_null())

    # Spain = national total minus Ceuta and Melilla (their autonomous-city rows)
    national = d.filter(pl.col(ccaa).is_null() & pl.col(prov).is_null())
    cm = d.filter(pl.col(ccaa).str.to_lowercase().str.contains('ceuta|melilla') & pl.col(prov).is_null())
    for label, part, n in (('national', national, 202), ('Ceuta + Melilla', cm, 404)):
        if part.height != n:
            raise ValueError(f'Age: expected {n} {label} rows (101 ages x 2 sexes), found {part.height}')
    if national['count'].null_count() or cm['count'].null_count():
        raise ValueError('Age: missing counts in the national or Ceuta/Melilla rows')
    age = (pl.concat([national.select('age', 'sex', 'count'),
                      cm.select('age', 'sex', -pl.col('count'))])
           .group_by('age', 'sex').agg(pl.col('count').sum()).sort('age', 'sex'))
    if age['age'].min() != 0 or age['age'].max() != 100:
        raise ValueError(f'Age: unexpected range {age["age"].min()}..{age["age"].max()}')
    write_csv(age, os.path.join(out, 'census', 'spa_age_pyramid_real.csv'))
    log(f'  total population: {age["count"].sum():,}')
    return age


# ── 2. Household sizes ────────────────────────────────────────────────────────
def build_household(download_dir: str, out: str) -> None:
    src = os.path.join(download_dir, 'ech_datos_2020.zip')
    log(f'Household sizes <- {src}')
    with zipfile.ZipFile(src) as outer:
        name = find_member(outer, r'datos_hogares_2020\.zip$')
        if name is None:
            raise FileNotFoundError(f'datos_hogares_2020.zip not in {src}: {outer.namelist()[:20]}')
        with zipfile.ZipFile(io.BytesIO(outer.read(name))) as inner:
            name = find_member(inner, r'(^|/)csv/echhogares_2020\.csv$')
            if name is None:
                raise FileNotFoundError(f'CSV/ECHHogares_2020.csv not in the zip: {inner.namelist()[:20]}')
            data = inner.read(name)
    header = data.split(b'\n', 1)[0].decode('utf-8', errors='ignore')
    sep = max(['\t', ';', ','], key=header.count)
    df = pl.read_csv(io.BytesIO(data), separator=sep, columns=['TAMTOHO'], schema_overrides={'TAMTOHO': pl.Int64})
    if df['TAMTOHO'].null_count() or df['TAMTOHO'].min() < 1:
        raise ValueError('Household: missing or non-positive TAMTOHO (household size)')
    # Sample households, not weighted by FACCAL: only the shares are meaningful
    hh = (df.select(pl.when(pl.col('TAMTOHO') >= 6).then(pl.lit('6+'))
                    .otherwise(pl.col('TAMTOHO').cast(pl.Utf8)).alias('size'))
          .group_by('size').agg(pl.len().cast(pl.Int64).alias('count')).sort('size'))
    if hh['size'].to_list() != ['1', '2', '3', '4', '5', '6+']:
        raise ValueError(f'Household: unexpected sizes {hh["size"].to_list()}')
    write_csv(hh, os.path.join(out, 'census', 'spa_household_real.csv'))
    log(f'  {hh["count"].sum():,} sample households')


# ── 3. Population by province and census section ─────────────────────────────
def read_sections_table(download_dir: str) -> pl.DataFrame:
    """Table 65031, YEAR, both sexes, all birthplaces: one row per nation/province/municipality/section."""
    src = os.path.join(download_dir, 'ine_65031.csv')
    log(f'Population table <- {src}')
    raw = read_ine_csv(src)
    needed = ['Provincias', 'Municipios', 'Secciones', 'Sexo', 'Lugar de nacimiento', 'Periodo', 'Total']
    missing = [c for c in needed if c not in raw.columns]
    if missing:
        raise KeyError(f'ine_65031.csv: missing columns {missing}; found {raw.columns}')
    places = set(raw['Lugar de nacimiento'].unique().to_list())
    if not {'España', 'Extranjero', 'Total'} <= places:
        raise ValueError(f'ine_65031.csv: unexpected birthplaces {places}. Wrong table?')
    sel = raw.filter((pl.col('Periodo') == YEAR) & (pl.col('Sexo') == 'Total')
                     & (pl.col('Lugar de nacimiento') == 'Total'))
    if sel.is_empty():
        raise ValueError(f'ine_65031.csv: no rows for {YEAR}')
    check_ine_numbers(sel, 'Total', 'ine_65031.csv')
    # '01 Araba/Álava' -> '01'; '01001 Alegria-Dulantzi' -> '01001';
    # '0100101001 Alegria-Dulantzi sección 01001' -> '0100101001' (CUSEC)
    df = sel.select(
        pl.col('Provincias').str.extract(r'^(\d{2})\s').alias('CPRO'),
        pl.col('Provincias').str.extract(r'^\d{2}\s+(.+)$').str.strip_chars().alias('name'),
        pl.col('Municipios').str.extract(r'^(\d{5})\s').alias('CMUN'),
        pl.col('Secciones').str.extract(r'^(\d{10})\s').alias('CUSEC'),
        ine_int('Total').alias('count'),
    )
    for col, src_col in (('CPRO', 'Provincias'), ('CMUN', 'Municipios'), ('CUSEC', 'Secciones')):
        if df[col].null_count() != sel[src_col].null_count():
            raise ValueError(f'ine_65031.csv: some {src_col} labels do not start with a code')
    df = df.with_columns(
        pl.when(pl.col('CUSEC').is_not_null()).then(pl.lit('section'))
        .when(pl.col('CMUN').is_not_null()).then(pl.lit('municipality'))
        .when(pl.col('CPRO').is_not_null()).then(pl.lit('province'))
        .otherwise(pl.lit('nation')).alias('level'))
    dups = df.select('level', 'CPRO', 'CMUN', 'CUSEC').is_duplicated().sum()
    if dups:
        raise ValueError(f'ine_65031.csv: {dups} duplicated rows')
    counts = dict(df.group_by('level').len().iter_rows())
    log(f'  rows per level: {counts}')

    # Hierarchy check (warnings only: INE tables add up, a mismatch means a parsing problem)
    nat = df.filter(pl.col('level') == 'nation')['count'].sum()
    prov = df.filter(pl.col('level') == 'province')
    log(f'  national total {nat:,}; sum of provinces {prov["count"].sum():,}')
    for child, parent, key in (('municipality', 'province', 'CPRO'), ('section', 'municipality', 'CMUN')):
        diff = (df.filter(pl.col('level') == child).group_by(key).agg(pl.col('count').sum().alias('children'))
                .join(df.filter(pl.col('level') == parent).select(key, 'count'), on=key)
                .filter(pl.col('children') != pl.col('count')))
        if diff.height:
            log(f'  WARNING: {diff.height} {parent} totals differ from the sum of their {child} rows')
    return df


def build_region_count(table: pl.DataFrame, out: str) -> pl.DataFrame:
    reg = (table.filter((pl.col('level') == 'province') & ~pl.col('CPRO').is_in(CEUTA_MELILLA))
           .select(pl.col('CPRO').cast(pl.Int64).alias('REGION'), 'count', pl.col('name').alias('den'))
           .sort('REGION'))
    if reg.height != 50 or reg['count'].null_count():
        raise ValueError(f'Regions: expected 50 provinces with a count, found {reg.height}')
    write_csv(reg, os.path.join(out, 'census', 'spa_region_count_real.csv'))
    log(f'  total population: {reg["count"].sum():,}')
    return reg


def read_sections_shapefile(download_dir: str) -> gpd.GeoDataFrame:
    """SECC_CE_<date>.shp from seccionado_2026.zip (searched in nested zips too)."""
    src = os.path.join(download_dir, 'seccionado_2026.zip')
    log(f'Census-section boundaries <- {src}')
    shp_re = re.compile(r'secc_ce_\d{8}\.shp$')

    def extract(zf: zipfile.ZipFile, tmp: str) -> str | None:
        names = zf.namelist()
        shps = sorted(n for n in names if shp_re.search(norm(n.replace('\\', '/'))))
        if shps:
            base = shps[-1][:-4]      # latest date if there are several
            for m in names:
                if m[:-4].lower() == base.lower() and m.lower()[-4:] in ('.shp', '.shx', '.dbf', '.prj', '.cpg'):
                    with open(os.path.join(tmp, os.path.basename(m)), 'wb') as fh:
                        fh.write(zf.read(m))
            return os.path.join(tmp, os.path.basename(shps[-1]))
        for n in names:
            if n.lower().endswith('.zip'):
                with zipfile.ZipFile(io.BytesIO(zf.read(n))) as inner:
                    found = extract(inner, tmp)
                if found:
                    return found
        return None

    with tempfile.TemporaryDirectory() as tmp:
        with zipfile.ZipFile(src) as zf:
            shp = extract(zf, tmp)
        if shp is None:
            raise FileNotFoundError(f'No SECC_CE_*.shp in {src}')
        log(f'  {os.path.basename(shp)}')
        gdf = gpd.read_file(shp, columns=['CUSEC', 'CPRO', 'CUMUN'])
    log(f'  {len(gdf):,} sections, {gdf.crs}')
    return gdf


def build_madrid_area(table: pl.DataFrame, sections: gpd.GeoDataFrame, out: str) -> None:
    pop = table.filter(pl.col('level') == 'section').select('CUSEC', pl.col('count').alias('population_real'))
    n_missing = pop['population_real'].null_count()
    log(f'  {pop.height:,} sections in the population table; {n_missing} with no population dropped '
        f'({pop.filter(pl.col("population_real").is_null() & pl.col("CUSEC").str.starts_with(MADRID_CITY)).height} '
        'in Madrid city)')
    pop = pop.filter(pl.col('population_real').is_not_null() & pl.col('CUSEC').str.starts_with(MADRID_CITY))
    madrid = sections[['CUSEC', 'geometry']].merge(pop.to_pandas(), on='CUSEC', how='right', validate='1:1')
    madrid = gpd.GeoDataFrame(madrid, geometry='geometry', crs=sections.crs).to_crs(epsg=AREA_CRS)
    no_geom = madrid.geometry.isna().sum()
    if no_geom:
        log(f'  WARNING: {no_geom} Madrid-city sections have no polygon in the 2026 boundaries')
    madrid['area_km2'] = madrid.geometry.area / 1e6
    madrid['population_real'] = madrid['population_real'].astype('int64')
    madrid = madrid[['CUSEC', 'area_km2', 'population_real', 'geometry']].sort_values('CUSEC').reset_index(drop=True)
    path = os.path.join(out, 'census', 'spa_area_real_madrid.geojson')
    if os.path.exists(path):
        os.remove(path)
    madrid.to_file(path, driver='GeoJSON')
    log(f'  {rel(path)}: {len(madrid):,} Madrid-city sections ({madrid["population_real"].sum():,} residents, '
        f'EPSG:{AREA_CRS})')


def build_region_shape(sections: gpd.GeoDataFrame, regions: pl.DataFrame, out: str) -> None:
    prov = sections[['CPRO', 'geometry']].dissolve(by='CPRO').reset_index()
    prov = prov[~prov['CPRO'].isin(CEUTA_MELILLA)]
    prov['COD_PROV'] = prov['CPRO'].astype(int)
    names = regions.select(pl.col('REGION').alias('COD_PROV'), pl.col('den').alias('NAME')).to_pandas()
    prov = prov.merge(names, on='COD_PROV', how='inner', validate='1:1')
    if len(prov) != regions.height:
        raise ValueError(f'Shapes: {regions.height - len(prov)} provinces have no polygon')
    prov = prov[['COD_PROV', 'NAME', 'geometry']].sort_values('COD_PROV').to_crs(epsg=4326)
    # dissolving sections leaves self-intersections; keep only the polygonal parts of the repair
    prov['geometry'] = prov.geometry.make_valid().apply(
        lambda g: unary_union([q for q in getattr(g, 'geoms', [g]) if q.geom_type in ('Polygon', 'MultiPolygon')]))
    geo = os.path.join(out, 'geography')
    os.makedirs(geo, exist_ok=True)
    for ext in ('.shp', '.shx', '.dbf', '.prj', '.cpg'):
        if os.path.exists(os.path.join(geo, 'spa_reg_shape' + ext)):
            os.remove(os.path.join(geo, 'spa_reg_shape' + ext))
    path = os.path.join(geo, 'spa_reg_shape.shp')
    prov.to_file(path, encoding='utf-8', promote_to_multi=True)
    log(f'  {rel(path)}: {len(prov)} provinces (WGS84)')


# ── 4. Origin-destination flows ───────────────────────────────────────────────
def mobility_members(zf: zipfile.ZipFile) -> dict[datetime.date, str]:
    """{date: member} of the 'Tabla 1.3 ... Flujos Origen-Destino ..._DDMM.xlsx' files of MOBILITY_MONTHS.
    A date found twice keeps its first file in the zip's order (as the author's notebook)."""
    members = {}
    for name in zf.namelist():
        n = norm(name.replace('\\', '/'))
        if not (n.endswith('.xlsx') and all(k in n for k in MOBILITY_KEYWORDS)):
            continue
        m = re.search(r'_(\d{2})(\d{2})\.xlsx$', n)
        if not m:
            log(f'  skipped (no date in the name): {name}')
            continue
        try:
            date = datetime.date(MOBILITY_YEAR, int(m.group(2)), int(m.group(1)))
        except ValueError:
            log(f'  skipped (invalid date in the name): {name}')
            continue
        if date.month not in MOBILITY_MONTHS:
            continue
        if date in members:
            log(f'  {date}: several files, keeping {members[date]}')
            continue
        members[date] = name
    if not members:
        raise FileNotFoundError(f'No {MOBILITY_KEYWORDS} files for months {sorted(MOBILITY_MONTHS)}')
    return members


def read_flow_table(xlsx: bytes) -> pl.DataFrame:
    """The sheet whose header row (after title rows) has the residence and destination codes."""
    sheets = pl.read_excel(io.BytesIO(xlsx), sheet_id=0, has_header=False, infer_schema_length=0)
    for sheet_name, raw in sheets.items():
        for i in range(min(raw.height, 30)):
            row = [norm(v) if v is not None else '' for v in raw.row(i)]
            if not (any('residencia' in v for v in row) and any('destino' in v for v in row)):
                continue

            def pick(*words):
                for j, v in enumerate(row):
                    if all(w in v for w in words):
                        return raw.columns[j]
                raise KeyError(f'Column {words} not found in {row}')

            cols = {pick('codigo', 'residencia'): 'residence_code',
                    pick('codigo', 'destino'): 'destination_code',
                    pick('flujo'): 'number_of_people'}
            return raw.slice(i + 1).select(list(cols)).rename(cols)
    raise ValueError("No sheet with a 'Código área de residencia' header")


def build_flux(download_dir: str, out: str) -> None:
    src = os.path.join(download_dir, 'movilidad_cotidiana_enero_noviembre_2021.zip')
    log(f'Flows <- {src}')
    frames = []
    with zipfile.ZipFile(src) as zf:
        members = mobility_members(zf)
        log(f'  {len(members)} days')
        for date, member in sorted(members.items()):
            df = read_flow_table(zf.read(member))
            frames.append(df.with_columns(pl.lit(date).alias('date')))
    data = pl.concat(frames)
    n_days = data['date'].n_unique()

    data = data.with_columns(
        pl.col('residence_code', 'destination_code').str.strip_chars().str.to_uppercase(),
        pl.col('number_of_people').cast(pl.Float64, strict=False),
    ).filter(pl.col('number_of_people') > 0)
    excluded = pl.col('residence_code').is_in(MOBILITY_EXCLUDED) | pl.col('destination_code').is_in(MOBILITY_EXCLUDED)
    log(f'  {data.height:,} daily flows; {data.filter(excluded).height:,} to or from Ceuta/Melilla dropped')
    data = data.filter(~excluded & ~pl.col('destination_code').is_in(MOBILITY_SPECIAL_DEST))

    # Mean daily flow: a route missing on a day (flows <= 15 are not published) counts as 0
    flux = (data.group_by('residence_code', 'destination_code')
            .agg((pl.col('number_of_people').sum() / n_days).alias('people'))
            .with_columns((pl.col('people') / pl.col('people').sum().over('residence_code')).alias('probability_gt'))
            .select(pl.col('residence_code').alias('origin_ID'), pl.col('destination_code').alias('dest_ID'),
                    'probability_gt')
            .sort('origin_ID', 'dest_ID'))
    os.makedirs(os.path.join(out, 'mobility'), exist_ok=True)
    path = os.path.join(out, 'mobility', 'spa_flux_gt.parquet')
    flux.write_parquet(path)
    sums = flux.group_by('origin_ID').agg(pl.col('probability_gt').sum())['probability_gt']
    log(f'  {rel(path)}: {flux.height:,} routes, {sums.len():,} origins, row sums {sums.min():.6f}–{sums.max():.6f}')


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--download-dir', default=DEFAULT_DOWNLOAD_DIR, help='Where download_ine.py saved the files.')
    p.add_argument('--output-dir', default=DEFAULT_OUTPUT_DIR)
    p.add_argument('--only', nargs='+', choices=STEPS,
                   help='Build only these: age, household, population (regions, Madrid map, province '
                        'shapes), flux.')
    args = p.parse_args()
    steps = args.only or STEPS
    out = args.output_dir
    global OUT_ROOT
    OUT_ROOT = out

    if 'age' in steps:
        age = build_age(args.download_dir, out)
    if 'household' in steps:
        build_household(args.download_dir, out)
    if 'population' in steps:
        table = read_sections_table(args.download_dir)
        regions = build_region_count(table, out)
        if 'age' in steps and regions['count'].sum() != age['count'].sum():
            log(f'  WARNING: provinces ({regions["count"].sum():,}) != age pyramid ({age["count"].sum():,})')
        sections = read_sections_shapefile(args.download_dir)
        build_madrid_area(table, sections, out)
        build_region_shape(sections, regions, out)
    if 'flux' in steps:
        build_flux(args.download_dir, out)
    log(f'Done -> {out}')


if __name__ == '__main__':
    main()
