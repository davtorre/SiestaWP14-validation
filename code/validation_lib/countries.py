"""Per-country settings shared by the dataset and figure steps.

Everything that differs between countries in the FIGURES lives here (names, age bins,
map setup, contact-matrix references). How each country's synthetic population is READ
lives in readers/<country>.py.
"""
from dataclasses import dataclass, field

import polars as pl

# EPSG:3857 boxes: areas whose centroid falls inside are drawn on the city map
ROME_WINDOW = (1_385_000, 1_395_000, 5_138_000, 5_148_000)       # central Rome
MADRID_WINDOW = (-418_000, -402_000, 4_918_000, 4_937_000)       # central Madrid


@dataclass(frozen=True)
class Country:
    key: str                     # 'italy' — name of the ground_truth/ subfolder and the CLI argument
    id: str                      # 'ita'   — prefix of every dataset, figure and stats file
    name: str                    # 'Italy' — figure titles
    # Age pyramid figure: lower edges of the age classes (last one open-ended)
    age_breaks: tuple
    # Region map
    region_dtype: type           # dtype of REGION in the region-count files and the shapefile
    region_spec: str             # 'provinces (Italy)' — left-map title
    region_shape: str            # file in ground_truth/<key>/geography/
    # City map
    city_name: str
    area_crs: int                # CRS of the area polygons (metres)
    area_key: str                # area identifier column in the area GT file
    city_window: tuple | None = None   # EPSG:3857 box of the zoom (None: use city_ids_prefix)
    city_ids_prefix: str | None = None # zoom = areas whose area_key, zero-padded to
    city_ids_width: int = 0            # city_ids_width characters, starts with city_ids_prefix
    # Contact matrices: file stem of the Prem references and of the Mistry files
    prem_stem: str = ''          # '<prem_stem>_prem_2017.csv'
    mistry_stem: str = ''        # '<mistry_stem>_Mistry.csv'
    polymod: bool = False        # POLYMOD only surveyed Italy among the three
    aliases: tuple = field(default_factory=tuple)


COUNTRIES = {
    'italy': Country(
        key='italy', id='ita', name='Italy', aliases=('ita', 'it'),
        age_breaks=tuple(range(0, 80, 5)),
        region_dtype=pl.Int64, region_spec='provinces (Italy)', region_shape='ita_reg_shape.shp',
        city_name='Rome (Italy)', area_crs=32632, area_key='census_tract_ID', city_window=ROME_WINDOW,
        prem_stem='italy', mistry_stem='Italy', polymod=True,
    ),
    'france': Country(
        key='france', id='fra', name='France', aliases=('fra', 'fr'),
        # the French author's ground truth is only available in these 10 classes
        age_breaks=(0, 3, 6, 11, 18, 25, 40, 55, 65, 80),
        region_dtype=pl.Utf8, region_spec='departments (France)', region_shape='fra_reg_shape.shp',
        city_name='Paris (France)', area_crs=2154, area_key='census_tract_ID', city_ids_prefix='075', city_ids_width=6,   # Paris arrondissements 0751xx
        prem_stem='france', mistry_stem='France', polymod=False,
    ),
    'spain': Country(
        key='spain', id='spa', name='Spain', aliases=('spa', 'es'),
        age_breaks=tuple(range(0, 80, 5)),
        region_dtype=pl.Int64, region_spec='provinces\n(Spain)', region_shape='spa_reg_shape.shp',
        city_name='Madrid (Spain)', area_crs=32629, area_key='CUSEC', city_window=MADRID_WINDOW,
        prem_stem='spain', mistry_stem='Spain', polymod=False,
    ),
}


def get_country(name: str) -> Country:
    name = name.lower()
    for c in COUNTRIES.values():
        if name == c.key or name in c.aliases:
            return c
    raise ValueError(f'Unknown country "{name}": use one of {", ".join(COUNTRIES)}.')
