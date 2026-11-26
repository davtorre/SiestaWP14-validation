"""Results figures: ports of the CURRENT cells of SIESTA_Results_Collection.ipynb, shared by
every country (the Italy and France packages' copies differed only in the per-country settings,
now in countries.py). Plotting code and parameters are kept as in the notebook; figures are saved
as PDF + PNG, and everything the notebook prints is written to a text file in the stats directory.
Call set_country() first.

  RC_07  Domain Check                          -> <id>_domain_check
  RC_08  Age pyramid + total error + household -> <id>_age_household_error (+ stats)
  RC_10  OD flow validation                    -> <id>_od_flow (+ stats)
  RC_11  Log confusion matrix (OD heatmap)     -> <id>_od_flow_heatmap
  RC_16  Region + city combined map            -> <id>_population_error_map (+ stats)

The household-configuration rank plot of the Italy package is not ported: its ground truth is
restricted ISTAT microdata.
"""
import io
import os
from contextlib import redirect_stdout

import geopandas as gpd
import matplotlib
matplotlib.use('Agg')
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import matplotlib.ticker as mticker
import matplotlib.ticker as ticker
import numpy as np
import polars as pl
from matplotlib.patches import ConnectionPatch, Rectangle
from matplotlib.ticker import LogFormatterSciNotation, LogLocator, NullFormatter
from scipy.stats import kendalltau, pearsonr, spearmanr

from .countries import Country
from .log_utils import save_figure

COUNTRY: Country | None = None


def set_country(country: Country) -> None:
    global COUNTRY
    COUNTRY = country


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _save(fig, figures_dir: str, stem: str, logger, **kwargs) -> list[str]:
    """Save fig as <figures_dir>/<id>_<stem>.pdf and .png (same savefig kwargs as the notebook)."""
    written = []
    for ext in ('pdf', 'png'):
        path = os.path.join(figures_dir, f'{COUNTRY.id}_{stem}.{ext}')
        if save_figure(fig, path, logger=logger, **kwargs) == 0:
            written.append(path)
    plt.close(fig)
    return written


def _write_stats(stats_dir: str, stem: str, text: str, logger) -> str:
    os.makedirs(stats_dir, exist_ok=True)
    path = os.path.join(stats_dir, f'{COUNTRY.id}_{stem}.txt')
    with open(path, 'w', encoding='utf-8') as f:
        f.write(text.rstrip() + '\n')
    logger.info(f'Statistics written to {path}')
    return path


# ---------------------------------------------------------------------------
# RC_07 — Domain Check
# ---------------------------------------------------------------------------
def domain_check(data: dict, figures_dir: str, stats_dir: str, logger) -> list[str]:
    nation_name = COUNTRY.name
    age_pyr_synth, age_pyr_real = data['age_synth'], data['age_real']
    hh_synth, hh_real = data['hh_synth'], data['hh_real']

    age_gender_domain_df = pl.DataFrame({
        'age': [age for age in range(0, 101)] + [age for age in range(0, 101)],
        'sex': [0   for age in range(0, 101)] + [1   for age in range(0, 101)]
    }, schema_overrides={'age': age_pyr_real.schema['age'], 'sex': age_pyr_real.schema['sex']})
    household_size_domain_df = pl.DataFrame({'size': ["1", "2", "3", "4", "5", "6+"]})

    cast = lambda df: df.with_columns(pl.col('age').cast(age_gender_domain_df.schema['age']),
                                      pl.col('sex').cast(age_gender_domain_df.schema['sex']))
    age_pyr_real, age_pyr_synth = cast(age_pyr_real), cast(age_pyr_synth)

    # --- Build plot DataFrames ---
    plot_df_real  = age_gender_domain_df.join(age_pyr_real,  on=['age', 'sex'], how='left').fill_null(0)
    plot_df_synth = age_gender_domain_df.join(age_pyr_synth, on=['age', 'sex'], how='left').fill_null(0)
    plot_df_hh_real  = household_size_domain_df.join(hh_real,  on='size', how='left').fill_null(0)
    plot_df_hh_synth = household_size_domain_df.join(hh_synth, on='size', how='left').fill_null(0)

    age_sex_labels = [f"{row['age']} (sex={row['sex']})" for row in plot_df_real.iter_rows(named=True)]
    hh_labels      = plot_df_hh_real['size'].to_list()

    # --- Domain checks (the notebook displays these) ---
    buf = io.StringIO()
    with redirect_stdout(buf), pl.Config(tbl_rows=-1):
        print("Age pyramid REAL — entries outside domain (null → 0):")
        print(age_pyr_real.join(age_gender_domain_df, on=['age', 'sex'], how='anti'))
        print("Age pyramid SYNTH — entries outside domain (null → 0):")
        print(age_pyr_synth.join(age_gender_domain_df, on=['age', 'sex'], how='anti'))
        print("Household REAL — entries outside domain (null → 0):")
        print(hh_real.join(household_size_domain_df, on=['size'], how='anti'))
        print("Household SYNTH — entries outside domain (null → 0):")
        print(hh_synth.join(household_size_domain_df, on=['size'], how='anti'))
        print("Age pyramid REAL header");  print(age_pyr_real.head())
        print("Age pyramid SYNTH header"); print(age_pyr_synth.head())
        print("Household REAL header");    print(hh_real.head())
        print("Household SYNTH header");   print(hh_synth.head())
    written = [_write_stats(stats_dir, 'domain_check', buf.getvalue(), logger)]

    # --- Plot setup ---
    fig = plt.figure(figsize=(16, 9))
    gs  = fig.add_gridspec(2, 2, hspace=0.5)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[1, 0])
    ax4 = fig.add_subplot(gs[1, 1])
    fig.suptitle(f'Domain Check — {nation_name}')

    ax1.plot(age_sex_labels, plot_df_real['count'].to_list())
    ax1.set_title('Age Pyramid — Real')
    ax1.set_xlabel('(age, sex)')
    ax1.set_ylabel('Count')
    ax1.set_xticks(range(0, len(age_sex_labels), 20))
    ax1.set_xticklabels(age_sex_labels[::20], rotation=45, ha='right')

    ax2.plot(age_sex_labels, plot_df_synth['count'].to_list())
    ax2.set_title('Age Pyramid — Synthetic')
    ax2.set_xlabel('(age, sex)')
    ax2.set_ylabel('Count')
    ax2.set_xticks(range(0, len(age_sex_labels), 20))
    ax2.set_xticklabels(age_sex_labels[::20], rotation=45, ha='right')

    ax3.plot(hh_labels, plot_df_hh_real['count'].to_list(), marker='o')
    ax3.set_title('Household Size — Real')
    ax3.set_xlabel('Household Size')
    ax3.set_ylabel('Count')

    ax4.plot(hh_labels, plot_df_hh_synth['count'].to_list(), marker='o')
    ax4.set_title('Household Size — Synthetic')
    ax4.set_xlabel('Household Size')
    ax4.set_ylabel('Count')

    return written + _save(fig, figures_dir, 'domain_check', logger)


# ---------------------------------------------------------------------------
# RC_08 — Age Pyramid Plot with Total Error Subplot
# ---------------------------------------------------------------------------
def age_household_error(data: dict, figures_dir: str, stats_dir: str, logger) -> list[str]:
    age_breaks = list(COUNTRY.age_breaks)
    pyramid_error_range = 10.5
    total_error_range = 3
    nation_name = COUNTRY.name
    major_tick_unit = None
    COL_FEMALE = 'crimson'
    COL_MALE = 'steelblue'
    COL_NEUTRAL = 'slategray'
    COL_GT_HH = '#173753'
    COL_SYNTH_HH = '#e55934'
    age_pyr_synth, age_pyr_real = data['age_synth'], data['age_real']
    hh_synth, hh_real = data['hh_synth'], data['hh_real']

    def aggregate_age_pyramid(df):
        '''Aggregate and count by sex and the country's age classes (last one open-ended).'''
        out_df = df.with_columns(age=pl.col('age').cut(age_breaks, left_closed=True))
        out_df = out_df.group_by('age', 'sex').agg(pl.col('count').sum())
        out_df = out_df.with_columns(
            pl.col('age').cast(pl.String).str.extract(r'\[?(\d+)', 1).cast(pl.Int64).alias('age_sort')
        )
        return out_df.sort('sex', 'age_sort').drop('age_sort')

    synth_df = aggregate_age_pyramid(age_pyr_synth)
    real_df = aggregate_age_pyramid(age_pyr_real)
    aggregate_df = synth_df.join(real_df, on=['age', 'sex'], how='left', suffix='_real', validate='1:1')
    df = aggregate_df.with_columns(
        ((pl.col("count") - pl.col("count_real")) / pl.col("count_real") * 100).alias("error")
    )
    grouped = (
        df.select(["age", "sex", "error"])
          .pivot(values="error", index="age", on="sex")
    )
    grouped_pd = grouped.to_pandas().set_index("age")
    grouped_pd = grouped_pd.iloc[
        grouped_pd.index.to_series()
        .apply(lambda x: float(str(x).strip('[').split(',')[0]))
        .argsort()
    ]
    grouped_pd = grouped_pd.iloc[::-1]

    male_synth = df.filter(pl.col("sex") == 0)["count"].sum()
    male_real = df.filter(pl.col("sex") == 0)["count_real"].sum()
    male_error = (male_synth - male_real) / male_real * 100
    female_synth = df.filter(pl.col("sex") == 1)["count"].sum()
    female_real = df.filter(pl.col("sex") == 1)["count_real"].sum()
    female_error = (female_synth - female_real) / female_real * 100
    total_synth = df["count"].sum()
    total_real = df["count_real"].sum()
    total_error = (total_synth - total_real) / total_real * 100

    mape_total = df["error"].abs().mean()
    mape_male = df.filter(pl.col("sex") == 0)["error"].abs().mean()
    mape_female = df.filter(pl.col("sex") == 1)["error"].abs().mean()
    mae_total = (df["count"] - df["count_real"]).abs().mean()
    mae_male = df.filter(pl.col("sex") == 0).select((pl.col("count") - pl.col("count_real")).abs()).mean().item()
    mae_female = df.filter(pl.col("sex") == 1).select((pl.col("count") - pl.col("count_real")).abs()).mean().item()
    rmse_total = np.sqrt(((df["count"] - df["count_real"])**2).mean())
    rmse_male = np.sqrt(df.filter(pl.col("sex") == 0).select(((pl.col("count") - pl.col("count_real"))**2)).mean().item())
    rmse_female = np.sqrt(df.filter(pl.col("sex") == 1).select(((pl.col("count") - pl.col("count_real"))**2)).mean().item())
    max_error_male = df.filter(pl.col("sex") == 0)["error"].abs().max()
    max_error_female = df.filter(pl.col("sex") == 1)["error"].abs().max()

    # --- Plot setup ---
    fig = plt.figure(figsize=(16, 9))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 2], hspace=0.5, wspace=0.3)
    ax1 = fig.add_subplot(gs[:, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[1, 1])

    # --- Subplot 1: Population Pyramid ---
    y = np.arange(len(grouped_pd))
    bar_width = 0.4
    male_col = '0' if '0' in grouped_pd.columns else 0
    female_col = '1' if '1' in grouped_pd.columns else 1
    ax1.barh(y - bar_width/2, grouped_pd[male_col], height=bar_width, label="Male", color=COL_MALE)
    ax1.barh(y + bar_width/2, grouped_pd[female_col], height=bar_width, label="Female", color=COL_FEMALE)
    ax1.set_xlabel("Relative Error (%) by Gender")
    ax1.set_ylabel("Age range")
    ax1.set_title(f"National age pyramid relative error")
    ax1.set_yticks(y)
    ax1.set_yticklabels(grouped_pd.index)
    fig.suptitle(nation_name)
    if pyramid_error_range is None:
        pyramid_range = grouped_pd.abs().max().max() * 1.1
    else:
        pyramid_range = pyramid_error_range
    ax1.set_xlim(-pyramid_range, pyramid_range)
    ax1.xaxis.set_major_formatter(mtick.PercentFormatter())
    ax1.axvline(0, color="black", linewidth=1.0)
    if major_tick_unit is not None:
        ax1.xaxis.set_major_locator(ticker.MultipleLocator(major_tick_unit))
        ax1.xaxis.set_minor_locator(ticker.MultipleLocator(major_tick_unit / 4.))
    ax1.grid(True, which="major", axis="x", linestyle="-", alpha=0.5)
    ax1.grid(True, which="minor", axis="x", linestyle="--", alpha=0.3)
    ax1.legend()

    # --- Subplot 2: Total Errors ---
    errors = [male_error, female_error, total_error]
    labels = ["Male", "Female", "Total"]
    colors = [COL_MALE, COL_FEMALE, COL_NEUTRAL]
    ax2.barh(labels, errors, color=colors)
    ax2.set_xlabel("Relative Error (%)")
    ax2.set_title("Total Error by Gender & Population")
    ax2.xaxis.set_major_formatter(mtick.PercentFormatter())
    if total_error_range is None:
        total_range = max(abs(male_error), abs(female_error), abs(total_error)) * 1.1
    else:
        total_range = total_error_range
    ax2.set_xlim(-total_range, total_range)
    ax2.xaxis.set_major_formatter(mtick.PercentFormatter())
    ax2.axvline(0, color="black", linewidth=1.0)
    if major_tick_unit is not None:
        ax2.xaxis.set_major_locator(ticker.MultipleLocator(major_tick_unit))
        ax2.xaxis.set_minor_locator(ticker.MultipleLocator(major_tick_unit / 3.))
    ax2.grid(True, which="major", axis="x", linestyle="-", alpha=0.5)
    ax2.grid(True, which="minor", axis="x", linestyle="--", alpha=0.3)

    # --- Subplot 3: Household Size Distribution (real vs synthetic) ---
    hh_df = hh_synth.join(hh_real, on='size', how='full', coalesce=True, suffix='_real')
    hh_df = hh_df.sort(by='size')
    hh_total_synth = hh_df['count'].sum()
    hh_total_real  = hh_df['count_real'].sum()
    hh_df = hh_df.with_columns([
        (pl.col('count')      / hh_total_synth * 100).alias('pct_synth'),
        (pl.col('count_real') / hh_total_real  * 100).alias('pct_real')
    ])
    hh_sizes     = hh_df['size'].to_list()
    hh_pct_real  = hh_df['pct_real'].to_list()
    hh_pct_synth = hh_df['pct_synth'].to_list()
    x_hh  = np.arange(len(hh_sizes))
    width = 0.35
    ax3.bar(x_hh - width/2, hh_pct_real,  width, label='Real',      color=COL_GT_HH)
    ax3.bar(x_hh + width/2, hh_pct_synth, width, label='Synthetic', color=COL_SYNTH_HH)
    ax3.set_xlabel('Household Size')
    ax3.set_ylabel('Percentage (%)')
    ax3.set_title(f'Household Size Distribution')
    ax3.set_xticks(x_hh)
    ax3.set_xticklabels(hh_sizes)
    ax3.legend(loc='upper right')
    ax3.yaxis.set_major_formatter(mtick.PercentFormatter())
    ax3.grid(True, which='major', axis='y', linestyle='-',  alpha=0.5)
    ax3.grid(True, which='minor', axis='y', linestyle='--', alpha=0.3)
    ax3.yaxis.set_minor_locator(ticker.AutoMinorLocator(4))

    # --- Statistics Text ---
    stats_text = f"""
POPULATION STATISTICS ({nation_name})
POPULATION TOTALS:
  Real Population:        {total_real:>15,.0f}  |  Male: {male_real:>12,.0f}  |  Female: {female_real:>12,.0f}
  Synthetic Population:   {total_synth:>15,.0f}  |  Male: {male_synth:>12,.0f}  |  Female: {female_synth:>12,.0f}
  Absolute Difference:    {total_synth-total_real:>15,.0f}  |  Male: {male_synth-male_real:>12,.0f}  |  Female: {female_synth-female_real:>12,.0f}
  Relative Error:         {total_error:>15.2f}%  |  Male: {male_error:>11.2f}%  |  Female: {female_error:>11.2f}%

ERROR METRICS (by Age-Sex bins):
  MAPE (Mean Absolute % Error):     Total: {mape_total:>6.2f}%  |  Male: {mape_male:>6.2f}%  |  Female: {mape_female:>6.2f}%
  MAE (Mean Absolute Error):        Total: {mae_total:>11,.0f}  |  Male: {mae_male:>11,.0f}  |  Female: {mae_female:>11,.0f}
  RMSE (Root Mean Squared Error):   Total: {rmse_total:>11,.0f}  |  Male: {rmse_male:>11,.0f}  |  Female: {rmse_female:>11,.0f}
  Max Absolute Error (any bin):     Male: {max_error_male:>6.2f}%  |  Female: {max_error_female:>6.2f}%
"""

    hh_sizes_arr     = np.array(hh_df['size'].to_list())
    hh_pct_real_arr  = np.array(hh_df['pct_real'].to_list())
    hh_pct_synth_arr = np.array(hh_df['pct_synth'].to_list())
    n_hh_real  = int(hh_df['count_real'].sum())
    n_hh_synth = int(hh_df['count'].sum())
    hh_total_error = (n_hh_synth - n_hh_real) / n_hh_real * 100
    hh_abs_errors = np.abs(hh_pct_synth_arr - hh_pct_real_arr)
    hh_mape       = float(np.mean(hh_abs_errors))
    hh_max_error  = float(np.max(hh_abs_errors))
    hh_max_size   = hh_sizes_arr[np.argmax(hh_abs_errors)]
    hh_count_real_arr  = np.array(hh_df['count_real'].to_list(), dtype=float)
    hh_count_synth_arr = np.array(hh_df['count'].to_list(),      dtype=float)
    hh_count_diff      = hh_count_synth_arr - hh_count_real_arr
    hh_mae_count  = float(np.mean(np.abs(hh_count_diff)))
    hh_rmse_count = float(np.sqrt(np.mean(hh_count_diff ** 2)))

    hh_stats_text = f"""
HOUSEHOLD STATISTICS ({nation_name})
HOUSEHOLD TOTALS:
  Real Households:        {n_hh_real:>15,.0f}
  Synthetic Households:   {n_hh_synth:>15,.0f}
  Absolute Difference:    {n_hh_synth - n_hh_real:>15,.0f}
  Relative Error:         {hh_total_error:>15.2f}%

ERROR METRICS (by Household Size bins):
  MAPE (Mean Absolute % Error, on share):  {hh_mape:>6.2f}%
  Max Absolute Error (any bin):            {hh_max_error:>6.2f}%  (size = {hh_max_size})
  MAE  (on household counts):              {hh_mae_count:>11,.0f}
  RMSE (on household counts):              {hh_rmse_count:>11,.0f}

PER-SIZE BREAKDOWN:
  {'Size':>6}  {'Real (%)':>10}  {'Synth (%)':>10}  {'Diff (pp)':>10}
  {'-'*46}"""
    for size, pr, ps in zip(hh_sizes_arr, hh_pct_real_arr, hh_pct_synth_arr):
        hh_stats_text += f"\n  {size:>6}  {pr:>10.2f}  {ps:>10.2f}  {ps-pr:>+10.2f}"

    written = [_write_stats(stats_dir, 'age_household_error_stats', stats_text + '\n' + hh_stats_text, logger)]
    return written + _save(fig, figures_dir, 'age_household_error', logger, bbox_inches='tight')


# ---------------------------------------------------------------------------
# RC_10 — OD flow validation
# ---------------------------------------------------------------------------
def od_flow(data: dict, figures_dir: str, stats_dir: str, logger) -> tuple[list[str], pl.DataFrame]:
    """Returns the written files and the filtered flux table that the heatmap cell reuses."""
    filterSize = 0
    remove_spines = True
    lim = [1e-5, 1]
    nationName = COUNTRY.name

    df = data['flux']
    if 'origin_size' in df.columns:
        df = df.filter(pl.col('origin_size') > filterSize)

    ORIGSIZE_COLORS = []
    N_BINS = 50
    INNER_PERCENTILES = (25, 75)
    OUTER_PERCENTILES = (5, 95)
    DEFAULT_COLOR = '#dc143c'

    if len(ORIGSIZE_COLORS) == 0:
        size_ranges = [(0, np.inf)]
        size_labels = 'None'
        size_colors = [DEFAULT_COLOR]
    else:
        bounds = [x[0] for x in ORIGSIZE_COLORS]
        colors = [x[1] for x in ORIGSIZE_COLORS]
        size_ranges = [(0, bounds[0])] + \
                      [(bounds[i], bounds[i+1]) for i in range(len(bounds)-1)] + \
                      [(bounds[-1], np.inf)]
        size_labels = [f'< {bounds[0]:,}'] + \
                      [f'{bounds[i]:,} – {bounds[i+1]:,}' for i in range(len(bounds)-1)] + \
                      [f'≥ {bounds[-1]:,}']
        size_colors = colors + [colors[-1]]

    nan_text = (f'NaNs in probability_gt:   {df["probability_gt"].is_nan().sum() + df["probability_gt"].is_null().sum()}\n'
                f'NaNs in frequency_synth:  {df["frequency_synth"].is_nan().sum() + df["frequency_synth"].is_null().sum()}\n')

    df = df.filter(
        pl.col("probability_gt").is_not_nan() & pl.col("probability_gt").is_not_null() &
        pl.col("frequency_synth").is_not_nan() & pl.col("frequency_synth").is_not_null()
    )
    df = df.filter(pl.col('frequency_synth') > 0)

    obs  = df['probability_gt'].to_numpy()
    pred = df['frequency_synth'].to_numpy()
    obs_min = obs[obs > 0].min()
    obs_max = obs.max()
    bin_edges   = np.logspace(np.log10(obs_min), np.log10(obs_max), N_BINS + 1)
    bin_centers = np.sqrt(bin_edges[:-1] * bin_edges[1:])
    log_bin_width = np.diff(np.log10(bin_edges)) * 0.7
    n_groups = len(size_ranges)
    x_min = obs_min * 0.5 if lim[0] is None else lim[0]
    x_max = obs_max * 2   if lim[1] is None else lim[1]

    fig, ax = plt.subplots(figsize=(6, 6))
    for g_idx, ((lo, hi), label, color) in enumerate(zip(size_ranges, size_labels, size_colors)):
        if len(ORIGSIZE_COLORS) == 0 or 'origin_size' not in df.columns:
            group_mask = np.ones(len(obs), dtype=bool)
        else:
            origin_size = df['origin_size'].to_numpy()
            group_mask  = (origin_size > lo) & (origin_size <= hi)
        obs_g  = obs[group_mask]
        pred_g = pred[group_mask]
        for b in range(N_BINS):
            in_bin = (obs_g >= bin_edges[b]) & (obs_g < bin_edges[b+1])
            vals   = pred_g[in_bin]
            if len(vals) < 2:
                continue
            median   = np.median(vals)
            p25, p75 = np.percentile(vals, INNER_PERCENTILES)
            p5,  p95 = np.percentile(vals, OUTER_PERCENTILES)
            offset_factor = 10 ** (log_bin_width[b] * 0.6 * (g_idx - n_groups / 2) / n_groups)
            x = bin_centers[b] * offset_factor
            half_w = bin_centers[b] * (10 ** (log_bin_width[b] * 0.5 / n_groups) - 1)
            ax.plot([x, x], [p5, p95], color=color, linewidth=1.2, alpha=0.4, zorder=1)
            rect = mpatches.FancyBboxPatch(
                (x - half_w, p25), 2 * half_w, p75 - p25,
                boxstyle="square,pad=0", linewidth=0.8, edgecolor='black',
                facecolor=color, alpha=0.7, zorder=2
            )
            ax.add_patch(rect)
            ax.plot([x - half_w, x + half_w], [median, median], color='black', linewidth=1.5, zorder=3)

    identity_lims = [x_min, x_max]
    ax.plot(identity_lims, identity_lims, '--', color='gray', linewidth=1.2)
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.xaxis.set_minor_locator(LogLocator(subs='all'))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_minor_locator(LogLocator(subs='all'))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(x_min, x_max)
    ax.grid(True, which='major', alpha=0.3)
    ax.grid(True, which='minor', alpha=0.1, linestyle=':')
    ax.set_title(f'{nationName}')
    ax.set_xlabel('Observed values (binned)')
    ax.set_ylabel('Predicted values')
    if remove_spines:
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
    else:
        ax.spines['top'].set_visible(True)
        ax.spines['right'].set_visible(True)
    if size_labels != 'None':
        legend_handles = [
            mpatches.Patch(facecolor=c, edgecolor='black', alpha=0.7, label=l)
            for c, l in zip(size_colors, size_labels)
        ]
        ax.legend(handles=legend_handles, title='Origin size', loc='upper left', framealpha=0.7)
    written = _save(fig, figures_dir, 'od_flow', logger, dpi=300)

    # --- OD Flow Statistics (sklearn's MAE/MSE replaced by their numpy definitions) ---
    valid_mask = (obs > 0) & (pred > 0)
    log_obs  = np.log10(obs[valid_mask])
    log_pred = np.log10(pred[valid_mask])
    pearson_r,  pearson_p  = pearsonr(obs[valid_mask],  pred[valid_mask])
    spearman_r, spearman_p = spearmanr(obs[valid_mask], pred[valid_mask])
    kendall_t,  kendall_p  = kendalltau(obs[valid_mask], pred[valid_mask])
    pearson_r_log,  _ = pearsonr(log_obs,  log_pred)
    spearman_r_log, _ = spearmanr(log_obs, log_pred)
    mae_log  = np.mean(np.abs(log_obs - log_pred))
    rmse_log = np.sqrt(np.mean((log_obs - log_pred) ** 2))
    mae_lin  = np.mean(np.abs(obs[valid_mask] - pred[valid_mask]))
    rmse_lin = np.sqrt(np.mean((obs[valid_mask] - pred[valid_mask]) ** 2))
    mean_log_bias    = np.mean(log_pred - log_obs)
    multiplicative_bias = 10 ** mean_log_bias
    frac_within_2x  = np.mean(np.abs(log_pred - log_obs) < np.log10(2))  * 100
    frac_within_10x = np.mean(np.abs(log_pred - log_obs) < 1.0)          * 100
    ss_res = np.sum((log_pred - log_obs) ** 2)
    ss_tot = np.sum((log_obs  - log_obs.mean()) ** 2)
    r2_log = 1 - ss_res / ss_tot
    cpc = 2 * np.sum(np.minimum(obs[valid_mask], pred[valid_mask])) / \
              (np.sum(obs[valid_mask]) + np.sum(pred[valid_mask]))

    od_stats_text = f"""
OD FLOW STATISTICS ({nationName})
  Total OD pairs:           {len(obs):>12,}
  Valid pairs (gt>0,syn>0): {valid_mask.sum():>12,}
  Filtered by origin_size:  {f'> {filterSize:,}':>12}

CORRELATION METRICS:
  Pearson's r   (linear):   {pearson_r:>10.4f}   (p = {pearson_p:.2e})
  Pearson's r   (log):      {pearson_r_log:>10.4f}
  Spearman's ρ  (linear):   {spearman_r:>10.4f}   (p = {spearman_p:.2e})
  Spearman's ρ  (log):      {spearman_r_log:>10.4f}
  Kendall's τ   (linear):   {kendall_t:>10.4f}   (p = {kendall_p:.2e})
  R²            (log):      {r2_log:>10.4f}

ERROR METRICS:
  MAE  (log₁₀ space):       {mae_log:>10.4f}  [decades]
  RMSE (log₁₀ space):       {rmse_log:>10.4f}  [decades]
  MAE  (linear):            {mae_lin:>10.4e}
  RMSE (linear):            {rmse_lin:>10.4e}

BIAS:
  Mean log bias:            {mean_log_bias:>+10.4f}  [decades]
  Multiplicative bias:      {multiplicative_bias:>10.4f}x  ({'over' if multiplicative_bias > 1 else 'under'}-prediction)

ACCURACY:
  Within factor of  2:      {frac_within_2x:>9.2f}%
  Within factor of 10:      {frac_within_10x:>9.2f}%
  CPC (Common Part of Commuters): {cpc:.4f}
"""
    written.append(_write_stats(stats_dir, 'od_flow_stats', nan_text + od_stats_text, logger))
    return written, df


# ---------------------------------------------------------------------------
# RC_11 — Visualization 2: Log confusion matrix
# ---------------------------------------------------------------------------
def od_flow_heatmap(df: pl.DataFrame, figures_dir: str, logger) -> list[str]:
    """df: the flux table as filtered by od_flow (the notebook reuses the same `df`)."""
    N_BINS = 50
    CMAP = 'GnBu'
    nationName = COUNTRY.name

    obs  = df['probability_gt'].to_numpy()
    pred = df['frequency_synth'].to_numpy()
    valid_mask = (obs > 0) & (pred > 0)
    obs  = obs[valid_mask]
    pred = pred[valid_mask]
    obs_min,  obs_max  = obs.min(),  obs.max()
    pred_min, pred_max = pred.min(), pred.max()
    global_min = min(obs_min, pred_min)
    global_max = max(obs_max, pred_max)
    bin_edges = np.logspace(np.log10(global_min), np.log10(global_max), N_BINS + 1)
    H, xedges, yedges = np.histogram2d(obs, pred, bins=[bin_edges, bin_edges])

    fig, ax = plt.subplots(figsize=(9, 9))
    im = ax.pcolormesh(
        xedges, yedges, H.T,
        norm=mcolors.LogNorm(vmin=1, vmax=H.max()),
        cmap=CMAP,
        shading='flat'
    )
    ax.plot([global_min, global_max], [global_min, global_max],
            '--', color='steelblue', linewidth=1.5, zorder=5)
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlim(global_min, global_max)
    ax.set_ylim(global_min, global_max)
    ax.set_aspect('equal')
    ax.set_xlabel('Ground truth')
    ax.set_ylabel('Predicted')
    ax.set_title(f'OD Flow Heatmap ({nationName})')
    ax.grid(True, alpha=0.3, which='both')
    cbar = fig.colorbar(im, ax=ax, pad=0.02, shrink=0.85)
    cbar.set_label('Number of OD pairs (log scale)', labelpad=12)
    plt.tight_layout()
    return _save(fig, figures_dir, 'od_flow_heatmap', logger, dpi=300)


# ---------------------------------------------------------------------------
# RC_16 — Combined region + city map (layout constants from RC_14)
# ---------------------------------------------------------------------------
def population_error_map(data: dict, shape_path: str, figures_dir: str, stats_dir: str, logger) -> list[str]:
    # ── Layout constants (calibration cell RC_14) ─────────────────
    left_title_fontsize        = 28
    right_title_fontsize       = 24
    region_cbar_label_fontsize = 22
    region_cbar_tick_fontsize  = 22
    city_cbar_label_fontsize   = 22
    city_cbar_tick_fontsize    = 22
    inset_xlabel_fontsize      = 18
    inset_ylabel_fontsize      = 18
    inset_tick_fontsize        = 10
    cbar_left_fraction         = 0.02
    cbar_right_fraction        = 0.02
    INSET_X = 0.0
    INSET_Y = 0.0
    INSET_W = 0.12
    INSET_H = 0.13

    # ── Nation config (countries.py) ──────────────────────────────
    nation_id     = COUNTRY.id
    nationSpec    = COUNTRY.region_spec
    CITY_NAME     = COUNTRY.city_name
    INPUT_CRS     = COUNTRY.area_crs
    nation_label  = COUNTRY.name

    # ── Shared parameters ─────────────────────────────────────────
    OUTPUT_CRS        = 3857
    MAP_ALPHA         = 0.5
    city_error_lim_pct    = -40, 40
    region_error_lim_pct  = -5, 5
    CITY_CMAP         = 'RdBu'
    REG_CMAP          = "PiYG"
    INSET_COLOR       = 'grey'
    MAP_LINEWIDTH     = 0.2
    USE_PLOT_FILTER   = True
    WHITE_RATIO       = 0.05
    N_BINS            = 30
    INNER_PCTILE_LO   = 25
    INNER_PCTILE_HI   = 75
    OUTER_PCTILE_LO   = 5
    OUTER_PCTILE_HI   = 95
    USE_TUKEY         = True
    CANDLE_COLOR      = "#dc143c"
    # Basemap tiles are off, as in the notebook (ctx.add_basemap is commented out there).

    # ── LEFT: Regional error map data ─────────────────────────────
    gdf = gpd.read_file(shape_path)
    logger.info(f'Region shapefile read from {shape_path} ({len(gdf)} regions).')
    gdf = gdf.to_crs(epsg=4326)
    if 'REGION' not in gdf.columns:
        gdf['REGION'] = gdf['COD_PROV'].astype(int)   # ISTAT ProvCM21_g / INE: COD_PROV = province code
    elif COUNTRY.region_dtype == pl.Utf8:
        gdf['REGION'] = gdf['REGION'].astype(str)     # France: '01'..'95', '2A', '2B'
    region_count_synth = data['region_synth']
    region_count_real  = data['region_real']

    df_reg = region_count_synth.join(
        region_count_real, on='REGION', how='left', suffix='_real', validate='1:1'
    )
    df_reg = df_reg.with_columns(
        ((pl.col("count") - pl.col("count_real")) / pl.col("count_real") * 100).alias("error")
    )
    df_reg = gdf.merge(
        df_reg.to_pandas()[['REGION', 'error']],
        left_on='REGION', right_on='REGION', how='left'
    )
    var = "error"
    if region_error_lim_pct is None:
        vmax_reg = df_reg[var].abs().max()
        vmin_reg = -vmax_reg
    else:
        vmin_reg = region_error_lim_pct[0]
        vmax_reg = region_error_lim_pct[1]
    norm_reg = mcolors.TwoSlopeNorm(vmin=vmin_reg, vcenter=0, vmax=vmax_reg)
    gdf_webmerc = df_reg.to_crs(epsg=3857)

    # ── RIGHT: City-level density map data ────────────────────────
    df_city = data['area'].copy()
    df_city["population_synth"] = df_city["population_synth"].astype(float)
    df_city["population_real"]  = df_city["population_real"].astype(float)
    df_web = df_city.set_crs(epsg=INPUT_CRS, allow_override=True).to_crs(epsg=OUTPUT_CRS)
    df_web['area_km2']       = df_city.set_crs(epsg=INPUT_CRS, allow_override=True).geometry.area / 1_000_000
    df_web['density_real']   = df_web['population_real']  / df_web['area_km2']
    df_web['density_synth']  = df_web['population_synth'] / df_web['area_km2']
    df_web["RE"] = (df_web["density_synth"] - df_web["density_real"]) / df_web["density_real"]
    df_web["AE"] = (df_web["density_synth"] - df_web["density_real"])

    # ── Ad-hoc preprocessing (city zoom) ──────────────────────────
    if COUNTRY.city_window is not None:   # Rome, Madrid: centroid inside an EPSG:3857 box
        CENTER_XMIN, CENTER_XMAX, CENTER_YMIN, CENTER_YMAX = COUNTRY.city_window
        centroids = df_web.geometry.centroid
        df_web["plot"] = (
            (centroids.x >= CENTER_XMIN) &
            (centroids.x <= CENTER_XMAX) &
            (centroids.y >= CENTER_YMIN) &
            (centroids.y <= CENTER_YMAX)
        )
    else:                                  # Paris: arrondissements, census_tract_ID 0751xx
        df_web["plot"] = (df_web[COUNTRY.area_key].astype(str).str.zfill(COUNTRY.city_ids_width)
                          .str.startswith(COUNTRY.city_ids_prefix))

    buf = io.StringIO()
    cmap_city = matplotlib.colormaps[CITY_CMAP]
    if city_error_lim_pct:
        MAP_VMIN = city_error_lim_pct[0] / 100.
        MAP_VMAX = city_error_lim_pct[1] / 100.
        norm_city = mcolors.TwoSlopeNorm(vmin=MAP_VMIN, vcenter=0, vmax=MAP_VMAX)
    else:
        re_vals = df_web["RE"].dropna()
        abs_max = max(abs(re_vals.min()), abs(re_vals.max()))
        print(f"Unset city_error_lim_pct, max_abs_err={abs_max:.4f}", file=buf)
        norm_city = mcolors.TwoSlopeNorm(vmin=-abs_max, vcenter=0, vmax=abs_max)

    df_plot = df_web[df_web["plot"] == True] if USE_PLOT_FILTER else df_web.copy()
    if len(df_plot) == 0:
        logger.warning("No rows with plot=True found, showing full extent.")
        df_plot = df_web.copy()

    xmin, ymin, xmax, ymax = df_plot.total_bounds
    zoom_rect = Rectangle(
        (xmin, ymin), xmax - xmin, ymax - ymin,
        fill=False, edgecolor=INSET_COLOR, linewidth=2, zorder=100
    )

    # ── Figure layout ─────────────────────────────────────────────
    fig, (ax_left, ax_right) = plt.subplots(
        1, 2, figsize=(16, 9), gridspec_kw={'width_ratios': [1, 1], 'hspace': 0.0}
    )

    gdf_webmerc.plot(
        column=var, cmap=REG_CMAP, norm=norm_reg,
        legend=False, ax=ax_left, alpha=0.7, edgecolor="black"
    )
    sm_left = plt.cm.ScalarMappable(cmap=REG_CMAP, norm=norm_reg)
    sm_left._A = []
    cbar_left = fig.colorbar(sm_left, fraction=cbar_left_fraction, ax=ax_left, pad=0.02, shrink=0.8, aspect=30,
                             location='left')
    cbar_left.ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=100, decimals=1))
    cbar_left.set_label('Relative Error', labelpad=15, fontsize=region_cbar_label_fontsize)
    cbar_left.ax.tick_params(labelsize=region_cbar_tick_fontsize)
    ax_left.set_axis_off()
    ax_left.set_title(f"Population relative error by {nationSpec}", pad=15, fontsize=left_title_fontsize)

    ax_left.add_patch(zoom_rect)
    con1 = ConnectionPatch(xyA=(xmax, ymax), coordsA=ax_left.transData,
                           xyB=(0, 1), coordsB=ax_right.transAxes, color=INSET_COLOR, linewidth=1.5)
    con2 = ConnectionPatch(xyA=(xmax, ymin), coordsA=ax_left.transData,
                           xyB=(0, 0), coordsB=ax_right.transAxes, color=INSET_COLOR, linewidth=1.5)
    fig.add_artist(con1)
    fig.add_artist(con2)

    df_plot.plot(
        column="RE", ax=ax_right, cmap=cmap_city, norm=norm_city,
        alpha=MAP_ALPHA, linewidth=MAP_LINEWIDTH, edgecolor="black", legend=False
    )
    sm_right = plt.cm.ScalarMappable(cmap=cmap_city, norm=norm_city)
    sm_right._A = []
    cbar_right = fig.colorbar(sm_right, ax=ax_right, fraction=cbar_right_fraction, shrink=0.8, aspect=30,
                              pad=0.04, location='right')
    cbar_right.ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1, decimals=0))
    cbar_right.set_label('Relative Error', labelpad=15, fontsize=city_cbar_label_fontsize)
    cbar_right.ax.tick_params(labelsize=city_cbar_tick_fontsize)
    ax_right.axis('on')
    ax_right.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)
    for spine in ax_right.spines.values():
        spine.set_edgecolor(INSET_COLOR)
    ax_right.set_title(f"{CITY_NAME}", pad=15, fontsize=right_title_fontsize)
    ax_right.grid(False)

    # ── RIGHT inset: candlestick ──────────────────────────────────
    fig.canvas.draw()
    right_pos = ax_right.get_position()
    ax_candle = fig.add_axes([right_pos.x0 + INSET_X, right_pos.y0 + INSET_Y, INSET_W, INSET_H])

    obs  = df_web["population_real"].to_numpy()
    pred = df_web["population_synth"].to_numpy()
    valid = np.isfinite(obs) & np.isfinite(pred) & (obs > 0) & (pred > 0)
    obs, pred = obs[valid], pred[valid]
    obs_min     = obs.min()
    obs_max     = obs.max()
    bin_edges   = np.logspace(np.log10(obs_min), np.log10(obs_max), N_BINS + 1)
    bin_centers = np.sqrt(bin_edges[:-1] * bin_edges[1:])
    log_bin_width = np.diff(np.log10(bin_edges)) * 0.7
    for b in range(N_BINS):
        in_bin = (obs >= bin_edges[b]) & (obs < bin_edges[b + 1])
        vals   = pred[in_bin]
        if len(vals) < 2:
            continue
        median   = np.median(vals)
        p25, p75 = np.percentile(vals, [INNER_PCTILE_LO, INNER_PCTILE_HI])
        x        = bin_centers[b]
        half_w   = x * (10 ** (log_bin_width[b] * 0.5) - 1)
        if USE_TUKEY:
            iqr        = p75 - p25
            whisker_lo = p25 - 1.5 * iqr
            whisker_hi = p75 + 1.5 * iqr
            in_range   = vals[(vals >= whisker_lo) & (vals <= whisker_hi)]
            whisker_lo = in_range.min() if len(in_range) > 0 else whisker_lo
            whisker_hi = in_range.max() if len(in_range) > 0 else whisker_hi
        else:
            whisker_lo, whisker_hi = np.percentile(vals, [OUTER_PCTILE_LO, OUTER_PCTILE_HI])
        ax_candle.plot([x, x], [whisker_lo, whisker_hi], color=CANDLE_COLOR, linewidth=1.0, alpha=0.4, zorder=1)
        rect = mpatches.FancyBboxPatch(
            (x - half_w, p25), 2 * half_w, p75 - p25, boxstyle="square,pad=0",
            linewidth=0.6, edgecolor='black', facecolor=CANDLE_COLOR, alpha=0.7, zorder=2
        )
        ax_candle.add_patch(rect)
        ax_candle.plot([x - half_w, x + half_w], [median, median], color='black', linewidth=1.2, zorder=3)

    EXTRA_SP = 1 - WHITE_RATIO
    ax_candle.plot([obs_min * EXTRA_SP, obs_max / EXTRA_SP], [obs_min * EXTRA_SP, obs_max / EXTRA_SP],
                   '--', color='gray', linewidth=1.0)
    ax_candle.set_xscale('log')
    ax_candle.set_yscale('log')
    ax_candle.set_xlim(obs_min * EXTRA_SP, obs_max / EXTRA_SP)
    ax_candle.set_ylim(obs_min * EXTRA_SP, obs_max / EXTRA_SP)
    ax_candle.set_xlabel("Ground Truth Population", fontsize=inset_xlabel_fontsize)
    ax_candle.set_ylabel("Synthetic Population",    fontsize=inset_ylabel_fontsize)
    ax_candle.xaxis.set_major_locator(LogLocator(base=10, numticks=15))
    ax_candle.yaxis.set_major_locator(LogLocator(base=10, numticks=15))
    ax_candle.xaxis.set_minor_locator(LogLocator(base=10, subs='auto', numticks=15))
    ax_candle.yaxis.set_minor_locator(LogLocator(base=10, subs='auto', numticks=15))
    ax_candle.tick_params(which='minor', length=3, width=0.5, labelsize=0)
    ax_candle.tick_params(which='major', length=6, width=1.0, labelsize=inset_tick_fontsize)
    ax_candle.xaxis.set_major_formatter(LogFormatterSciNotation())
    ax_candle.yaxis.set_major_formatter(LogFormatterSciNotation())
    ax_candle.set_facecolor("#ffffff")
    ax_candle.grid(True, linewidth=0.4, which='major')
    ax_candle.grid(True, linewidth=0.2, alpha=0.5, which='minor', linestyle='--')
    for spine in ax_candle.spines.values():
        spine.set_linewidth(0.5)
    for ax_inset in [ax_candle]:
        ax_inset.patch.set_alpha(0.85)
        for spine in ax_inset.spines.values():
            spine.set_edgecolor('gray')
            spine.set_linewidth(0.8)

    plt.tight_layout()
    written = _save(fig, figures_dir, 'population_error_map', logger, bbox_inches="tight", dpi=300)

    # ── Statistics (everything the notebook prints after the plot) ─
    with redirect_stdout(buf):
        _print_map_stats(nation_label, region_count_synth, region_count_real, df_reg, df_web, df_plot, obs, pred)
    written.append(_write_stats(stats_dir, 'population_error_map_stats', buf.getvalue(), logger))
    return written


def _pct_lines(values, scale=1.0):
    p = np.percentile(values, [0, 5, 25, 50, 75, 95, 100])
    for name, v in zip(('min', 'p05', 'p25', 'p50', 'p75', 'p95', 'max'), p):
        suffix = '%' if scale != 1.0 else ''
        print(f"{name + ':':6s} {v*scale:8.3f}{suffix}")


def _print_map_stats(nation_label, region_count_synth, region_count_real, df_reg, df_web, df_plot, obs, pred):
    print(f"\nNation: {nation_label}")

    reg_synth_pd = region_count_synth.to_pandas()
    reg_real_pd  = region_count_real.to_pandas()
    total_reg_real  = reg_real_pd["count"].sum()
    total_reg_synth = reg_synth_pd["count"].sum()
    print("\n--- Regional totals (provinces/departments) ---")
    print(f"Total ground-truth population (regional): {total_reg_real:,.0f}")
    print(f"Total synthetic population   (regional): {total_reg_synth:,.0f}")
    total_reg_rel_err = (total_reg_synth - total_reg_real) / total_reg_real * 100.0
    print(f"Total relative error (synthetic vs real, regional): {total_reg_rel_err:.3f}%")

    reg_err = df_reg["error"].to_numpy()
    reg_err = reg_err[np.isfinite(reg_err)]
    print("\n--- Regional relative error distribution (per province/department, %) ---")
    if reg_err.size:
        _pct_lines(reg_err)
    else:
        print("No province has both a real and a synthetic count.")

    print("\n--- Census-tract statistics ---")
    print(f"Total census tracts in dataset (df_web): {len(df_web):,}")
    print(f"Census tracts visualized on right map (df_plot): {len(df_plot):,}")

    re_density_all = df_web["RE"].to_numpy()
    re_density_all = re_density_all[np.isfinite(re_density_all)]
    if re_density_all.size > 0:
        print("\nDensity-based RE over ALL tracts ( (density_synth - density_real) / density_real )")
        _pct_lines(re_density_all, 100)
    else:
        print("\nNo finite density-based RE values found in df_web.")

    re_density_plot = df_plot["RE"].to_numpy()
    re_density_plot = re_density_plot[np.isfinite(re_density_plot)]
    if re_density_plot.size > 0:
        print("\nDensity-based RE over TRACTS SHOWN ON MAP (df_plot)")
        _pct_lines(re_density_plot, 100)
    else:
        print("\nNo finite density-based RE values found in df_plot.")

    for label, frame in (("ALL tracts", df_web), ("TRACTS SHOWN ON MAP (df_plot)", df_plot)):
        pop_real = frame["population_real"].to_numpy()
        pop_synth = frame["population_synth"].to_numpy()
        mask = np.isfinite(pop_real) & np.isfinite(pop_synth) & (pop_real > 0)
        if mask.any():
            re_pop = (pop_synth[mask] - pop_real[mask]) / pop_real[mask]
            print(f"\nPopulation-based RE over {label} ( (pop_synth - pop_real) / pop_real )")
            _pct_lines(re_pop, 100)
        else:
            print(f"\nNo valid population-based RE values found for {label} (check population_real > 0).")

    print("\n--- Pearson correlation (inset data: tract-level populations) ---")
    valid = np.isfinite(obs) & np.isfinite(pred) & (obs > 0) & (pred > 0)
    obs_valid, pred_valid = obs[valid], pred[valid]
    if len(obs_valid) > 1:
        r, pval = pearsonr(obs_valid, pred_valid)
        print(f"Pearson r (population_real vs population_synth): {r:.6f}")
        print(f"p-value: {pval:.3e}")
        print(f"N (tracts used): {len(obs_valid)}")
    else:
        print("Not enough valid observations to compute Pearson correlation.")

    print("\n--- Coverage check: provinces in GT but missing in synthetic ---")
    gt_regions     = set(region_count_real["REGION"].to_list())
    synth_regions  = set(region_count_synth["REGION"].to_list())
    missing_in_synth = sorted(gt_regions - synth_regions)
    extra_in_synth   = sorted(synth_regions - gt_regions)
    print(f"Number of regions in GT:      {len(gt_regions)}")
    print(f"Number of regions in synth:   {len(synth_regions)}")
    if missing_in_synth:
        print(f"\nRegions present in GT but MISSING in synthetic ({len(missing_in_synth)}):")
        for r in missing_in_synth:
            print(f"  - {r}")
    else:
        print("\nAll GT regions are present in the synthetic data.")
    if extra_in_synth:
        print(f"\nRegions present in synthetic but NOT in GT ({len(extra_in_synth)}):")
        for r in extra_in_synth:
            print(f"  - {r}")

    print("\n--- Exact-match census tracts (RE == 0) ---")
    for label, frame in [("ALL tracts (df_web)", df_web), ("TRACTS SHOWN ON MAP (df_plot)", df_plot)]:
        n_tracts = len(frame)
        n_exact  = int((frame["RE"] == 0).sum())
        n_under  = int((frame["RE"] < 0).sum())
        n_over   = int((frame["RE"] > 0).sum())
        print(f"{label}:")
        print(f"  exact match:     {n_exact:,} / {n_tracts:,}  ({100 * n_exact / max(n_tracts, 1):.2f}%)")
        print(f"  underestimated:  {n_under:,}")
        print(f"  overestimated:   {n_over:,}")

