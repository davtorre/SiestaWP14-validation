"""
contact_figures.py

Household contact-matrix validation of a synthetic population against the reference surveys
of its country. Port of SIESTA_Contact_Matrices_v2.ipynb, shared by every country:

  Global configuration          -> AGE_BREAK, REDISTRIBUTE_REFERENCE_SURVEYS
  Rebinning utilities           -> digitize_series, rebin_dataframe (+ helpers)
  Load reference + synthetic    -> load_references, synth_from_contacts
  Mistry et al. data            -> load_mistry (files in reference_dir, no download)
  Plots                         -> overview figure (synth heatmap, survey heatmaps +
                                   relative errors, GT vs synth scatter, force of
                                   infection, cumulative eigenvalue spectrum)
  GT vs Synth linked scatter    -> linked scatter figure
  Correlation table + legend    -> LaTeX rows/table, legend figure

Only the file loading differs from the notebook; plotting code and parameters
(normalisation, colours, limits, titles) are the notebook's. POLYMOD (Mossong et al. 2008)
surveyed Italy but not France or Spain, so it is enabled for Italy only, and the legend
and table list the surveys actually loaded. Call set_country() first.

Reference files expected in reference_dir (<prem> / <Mistry> = the country's file stems):
  polymod_<prem>.csv                   part_age, cnt_age, contact_rate      (Mossong et al. 2008; Italy)
  participants_<prem>_polymod.csv      age_group, participants, ..., lower_age_limit      (Italy)
  <prem>_prem_2017.csv                 part_age, cnt_age, contact_rate, part_count
  <prem>_prem_2020.csv                 part_age, cnt_age, contact_rate, part_count   (Prem et al. 2021)
  <Mistry>_Mistry.csv                  85 x 85, no header (Mistry et al. 2021, household setting)
  <Mistry>_Mistry_age_distribution.csv age, count, no header
"""

import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from matplotlib.gridspec import GridSpec
from polars.testing import assert_frame_equal
from scipy.stats import pearsonr, spearmanr

from validation_lib.countries import Country
from validation_lib.log_utils import save_figure
from validation_lib.style import apply_style

# ── Global configuration (notebook "Global configuration" cell) ──────────────
NATION = None      # set by set_country()
NATION_ID = None
AGE_BREAK = [0, 10, 18, 30, 60, 75]
REDISTRIBUTE_REFERENCE_SURVEYS = True

# ── Overview cell parameters ─────────────────────────────────────────────────
SURVEY_ENABLED = {'Mistry': True, 'Prem2020': True, 'Prem2017': True, 'Polymod': False}   # Polymod: set_country()
COUNTRY: Country | None = None


def set_country(country: Country) -> None:
    global COUNTRY, NATION, NATION_ID
    COUNTRY, NATION, NATION_ID = country, country.name, country.id
    SURVEY_ENABLED['Polymod'] = country.polymod
NORMALIZE = 'Mean'                       # 'Mean', 'Spectral Radius', 'Row', 'No'
COLOR_MISTRY = '#219ebc'
COLOR_PREM2020 = '#023047'
COLOR_PREM2017 = '#ffb703'
COLOR_POLYMOD = '#fb8500'
COLOR_SYNTH = '#000000'
COLOR_CONTACTS_HM = 'Blues'
COLOR_ERRORS_HM = 'coolwarm_r'

# ── Linked-scatter cell parameters ───────────────────────────────────────────
PLOT_PEARSON = True
PLOT_SPEARMAN = True
REMOVE_SPINES = True
SHOW_LEGEND = False
FORCE_LIMS = [0, 7]

# ── Table cell parameters ────────────────────────────────────────────────────
BUILD_FULL_TABLE = False                 # the notebook prints the rows only; both are written here

FIG_DPI = 300
LINKED_SCATTER_DPI = 600


# ═════════════════════════════════════════════════════════════════════════════
# Rebinning utilities
# ═════════════════════════════════════════════════════════════════════════════
def digitize_series(series, age_break, right=False, lower_limit=True):
    inds = np.digitize(series, age_break, right=right)
    if lower_limit:
        assert np.all(inds != 0), f"Value below lowest extreme = {age_break[0]} found. Make sure all values in series are >= {age_break[0]}"
        return np.array(age_break)[inds - 1]
    else:
        assert np.all(inds != len(age_break) + 1), f"Value above highest extreme = {age_break[-1]} found. Make sure all values in series are <= {age_break[-1]}"
        return np.array(age_break)[inds]


def rebin_dataframe(df: pl.DataFrame, age_breaks, redistribute: bool = False) -> pl.DataFrame:
    """
    Rebin a (part_age, cnt_age, contact_rate, part_count) contact-matrix dataframe
    onto a new set of age bins.

    Bin edges (both the dataframe's own and `age_breaks`) are lower edges of
    left-closed, right-open intervals, with the last edge open-ended
    (i.e. [last, inf)).

    If every value in `age_breaks` is already a bin edge in the dataframe, the
    rebin is exact (a pure re-aggregation). Otherwise:
      - redistribute=False: raises.
      - redistribute=True: approximates by spreading each source bin's
        participants and contacts uniformly over its single-year ages, then
        re-aggregating onto `age_breaks` (reasonable for young age groups, a
        poor approximation for old ones).
    """
    required = {'part_age', 'cnt_age', 'contact_rate', 'part_count'}
    missing_cols = required - set(df.columns)
    if missing_cols:
        raise ValueError(f"rebin_dataframe: dataframe is missing required column(s) {sorted(missing_cols)}")

    source_breaks = sorted(set(df['part_age'].to_list()) | set(df['cnt_age'].to_list()))
    target_breaks = sorted(set(age_breaks))

    missing_breaks = [b for b in target_breaks if b not in source_breaks]

    if missing_breaks:
        if not redistribute:
            raise ValueError(
                f"Cannot rebin to age_breaks {target_breaks}: edge(s) {missing_breaks} "
                f"are not bin edges in the source data (source bins: {source_breaks}). "
                f"Pass redistribute=True to approximate via uniform redistribution."
            )
        below = [b for b in missing_breaks if b < source_breaks[0]]
        above = [b for b in missing_breaks if b > source_breaks[-1]]
        if below or above:
            raise ValueError(
                f"Cannot redistribute past the edges of the source data: requested "
                f"edge(s) {below + above} fall outside the source's bin range "
                f"[{source_breaks[0]}, {source_breaks[-1]}] (the top bin is open-ended, "
                f"[{source_breaks[-1]}, inf), and has no assumable width)."
            )
        df = _redistribute_to_single_year(df, source_breaks)

    return _aggregate_to_breaks(df, target_breaks)


def _redistribute_to_single_year(df: pl.DataFrame, source_breaks) -> pl.DataFrame:
    """Spread each finite [a, b) source bin uniformly over ages a..b-1.
    The open-ended top bin [source_breaks[-1], inf) is left as a single row."""
    widths = {source_breaks[i]: source_breaks[i + 1] - source_breaks[i] for i in range(len(source_breaks) - 1)}

    part_count_marginal = df.select('part_age', 'part_count').unique()
    if part_count_marginal['part_age'].n_unique() != len(part_count_marginal):
        raise ValueError("rebin_dataframe: part_count is not consistent per part_age in the input dataframe.")

    fine_counts = []
    for age, count in zip(part_count_marginal['part_age'].to_list(), part_count_marginal['part_count'].to_list()):
        w = widths.get(age, 1)
        share = count / w
        for fine_age in range(age, age + w):
            fine_counts.append((fine_age, share))
    df_part_count_fine = pl.DataFrame(fine_counts, schema=['part_age', 'part_count'], orient='row')

    df_contacts = df.with_columns(contacts=pl.col('contact_rate') * pl.col('part_count'))
    fine_rows = []
    for part_age, cnt_age, contacts in zip(
        df_contacts['part_age'].to_list(), df_contacts['cnt_age'].to_list(), df_contacts['contacts'].to_list()
    ):
        w_part = widths.get(part_age, 1)
        w_cnt = widths.get(cnt_age, 1)
        share = contacts / (w_part * w_cnt)
        for fine_part_age in range(part_age, part_age + w_part):
            for fine_cnt_age in range(cnt_age, cnt_age + w_cnt):
                fine_rows.append((fine_part_age, fine_cnt_age, share))
    df_contacts_fine = pl.DataFrame(fine_rows, schema=['part_age', 'cnt_age', 'contacts'], orient='row')
    df_contacts_fine = df_contacts_fine.group_by('part_age', 'cnt_age').agg(pl.sum('contacts'))

    df_fine = df_contacts_fine.join(df_part_count_fine, on='part_age', validate='m:1')
    df_fine = df_fine.with_columns(contact_rate=pl.col('contacts') / pl.col('part_count'))
    return df_fine.select('part_age', 'cnt_age', 'contact_rate', 'part_count')


def _aggregate_to_breaks(df: pl.DataFrame, target_breaks) -> pl.DataFrame:
    part_count_marginal = df.select('part_age', 'part_count').unique()
    if part_count_marginal['part_age'].n_unique() != len(part_count_marginal):
        raise ValueError("rebin_dataframe: part_count is not consistent per part_age in the input dataframe.")

    df_contacts = df.with_columns(contacts=pl.col('contact_rate') * pl.col('part_count'))
    df_contacts = df_contacts.with_columns(
        part_age=pl.Series(digitize_series(df_contacts['part_age'], target_breaks)),
        cnt_age=pl.Series(digitize_series(df_contacts['cnt_age'], target_breaks)),
    )
    df_contacts = df_contacts.group_by('part_age', 'cnt_age').agg(pl.sum('contacts')).sort('part_age', 'cnt_age')

    part_count_marginal = part_count_marginal.with_columns(
        part_age=pl.Series(digitize_series(part_count_marginal['part_age'], target_breaks))
    )
    part_count_marginal = part_count_marginal.group_by('part_age').agg(pl.sum('part_count')).sort('part_age')

    df_out = df_contacts.join(part_count_marginal, on='part_age', validate='m:1')
    df_out = df_out.with_columns(contact_rate=pl.col('contacts') / pl.col('part_count'))
    return df_out.select('part_age', 'cnt_age', 'contact_rate', 'part_count').sort('part_age', 'cnt_age')


# ═════════════════════════════════════════════════════════════════════════════
# Loading
# ═════════════════════════════════════════════════════════════════════════════
def _ref(reference_dir: str, name: str) -> str:
    path = os.path.join(reference_dir, name)
    if not os.path.exists(path):
        raise FileNotFoundError(f'Reference contact matrix file not found: {path}')
    return path


def load_references(reference_dir: str, logger):
    """POLYMOD (+ participants; Italy only, else None), Prem 2017, Prem 2021 rebinned onto AGE_BREAK."""
    stem = COUNTRY.prem_stem
    if COUNTRY.polymod:
        logger.info(f'Reading POLYMOD, Prem 2017 and Prem 2021 matrices from {reference_dir}')
        df_polymod = pl.read_csv(_ref(reference_dir, f'polymod_{stem}.csv'))
        df_polymod_participant = pl.read_csv(_ref(reference_dir, f'participants_{stem}_polymod.csv'))
        df_polymod_participant = df_polymod_participant.select('lower_age_limit', 'participants').rename(
            {'lower_age_limit': 'part_age', 'participants': 'part_count'})
        df_polymod = df_polymod.join(df_polymod_participant, on='part_age', how='left', validate='m:1')
        df_polymod = rebin_dataframe(df_polymod, AGE_BREAK, redistribute=REDISTRIBUTE_REFERENCE_SURVEYS)
    else:
        logger.info(f'Reading Prem 2017 and Prem 2021 matrices from {reference_dir} (no POLYMOD for {NATION})')
        df_polymod = None

    df_prem_2017 = pl.read_csv(_ref(reference_dir, f'{stem}_prem_2017.csv'))
    df_prem_2017 = rebin_dataframe(df_prem_2017, AGE_BREAK, redistribute=REDISTRIBUTE_REFERENCE_SURVEYS)
    df_prem_2020 = pl.read_csv(_ref(reference_dir, f'{stem}_prem_2020.csv'))
    df_prem_2020 = rebin_dataframe(df_prem_2020, AGE_BREAK, redistribute=REDISTRIBUTE_REFERENCE_SURVEYS)
    return df_polymod, df_prem_2017, df_prem_2020


def load_mistry(reference_dir: str, logger) -> pl.DataFrame:
    """Mistry et al. household matrix (85x85, 1-year) + age distribution -> AGE_BREAK."""
    logger.info(f'Reading Mistry et al. (2021) matrix from {reference_dir}')
    # Headerless files: columns are named by position, not by polars' auto-generated names
    # (column_1, ...), whose numbering is not the same in every polars version.
    age_range_mistry = list(range(0, 85))
    df_contacts_mistry_raw = pl.read_csv(_ref(reference_dir, f'{COUNTRY.mistry_stem}_Mistry.csv'), has_header=False,
                                         new_columns=[str(i) for i in age_range_mistry])
    df_pop_mistry_raw = pl.read_csv(_ref(reference_dir, f'{COUNTRY.mistry_stem}_Mistry_age_distribution.csv'),
                                    has_header=False, new_columns=['part_age', 'part_count'])
    if df_contacts_mistry_raw.shape != (85, 85):
        raise ValueError(f'Mistry matrix is {df_contacts_mistry_raw.shape}, expected (85, 85)')

    df_contacts_mistry = df_contacts_mistry_raw.with_columns(part_age=pl.Series(age_range_mistry))
    df_contacts_mistry = df_contacts_mistry.unpivot(
        index='part_age', variable_name='cnt_age', value_name='contact_rate'
    ).with_columns(cnt_age=pl.col('cnt_age').cast(pl.Int64))
    df_pop_mistry = df_pop_mistry_raw.with_columns(
        part_age=pl.col('part_age').cast(pl.Int16), part_count=pl.col('part_count').cast(pl.Int32))
    df_contacts_mistry = df_contacts_mistry.join(df_pop_mistry, on='part_age', validate='m:1')

    # Symmetry of the raw (1-year) contacts matrix
    df_contacts_check = df_contacts_mistry.with_columns(contacts=pl.col('contact_rate') * pl.col('part_count'))
    df_sym = df_contacts_check.rename({'part_age': 'cnt_age', 'cnt_age': 'part_age'})
    df_sym = df_sym.select('part_age', 'cnt_age', 'contacts').sort('part_age', 'cnt_age')
    assert_frame_equal(df_sym, df_contacts_check.select('part_age', 'cnt_age', 'contacts').sort('part_age', 'cnt_age'))

    return rebin_dataframe(df_contacts_mistry, AGE_BREAK, redistribute=False)


def synth_from_contacts(contacts_synth: pl.DataFrame) -> pl.DataFrame:
    """(part_age, cnt_age, contacts, part_count) -> contact_rate rebinned onto AGE_BREAK."""
    df_synth = contacts_synth.with_columns(
        contact_rate=pl.col('contacts') / pl.col('part_count')
    ).select('part_age', 'cnt_age', 'contact_rate', 'part_count')
    return rebin_dataframe(df_synth, AGE_BREAK, redistribute=REDISTRIBUTE_REFERENCE_SURVEYS)


# ═════════════════════════════════════════════════════════════════════════════
# Overview-cell helpers
# ═════════════════════════════════════════════════════════════════════════════
def _matrix(df: pl.DataFrame, values: str = 'contact_rate') -> np.ndarray:
    return (
        df.pivot(index='part_age', on='cnt_age', values=values)
        .sort('part_age')
        .drop('part_age')
        .to_numpy()
    )


def normalize_df(df: pl.DataFrame, how='Mean') -> pl.DataFrame:
    if how == "Mean":
        return df.with_columns(contact_rate=pl.col('contact_rate') / df['contact_rate'].mean())
    elif how == "Spectral Radius":
        C = _matrix(df)
        spectral_radius = np.max(np.abs(np.linalg.eigvals(C)))
        return df.with_columns(contact_rate=pl.col('contact_rate') / spectral_radius)
    elif how == "Row":
        C = _matrix(df)
        row_sums = C.sum(axis=1, keepdims=True)
        C_norm = C / row_sums
        part_ages = sorted(df['part_age'].unique().to_list())
        cnt_ages = sorted(df['cnt_age'].unique().to_list())
        rows = [
            {'part_age': p, 'cnt_age': c, 'contact_rate': C_norm[i, j]}
            for i, p in enumerate(part_ages)
            for j, c in enumerate(cnt_ages)
        ]
        return pl.DataFrame(rows).with_columns([
            pl.col('part_age').cast(df['part_age'].dtype),
            pl.col('cnt_age').cast(df['cnt_age'].dtype),
        ])
    elif how == "No":
        return df.clone()
    else:
        raise ValueError(f"Unknown normalization method: {how}")


def to_matrix(df, col: str) -> np.ndarray:
    return df.to_pandas().pivot(index='part_age', columns='cnt_age', values=col).values


def compute_foi(df: pl.DataFrame) -> tuple[list, np.ndarray]:
    """Force of infection per age group, from the spectral-radius-normalised matrix."""
    ages = sorted(df['part_age'].unique().to_list())
    C = _matrix(df)
    spectral_radius = np.max(np.abs(np.linalg.eigvals(C)))
    C_norm = C / spectral_radius
    return ages, C_norm.sum(axis=1)


def compute_cumulative_eigenvalues(df: pl.DataFrame) -> np.ndarray:
    C = _matrix(df)
    eigvals = np.sort(np.abs(np.linalg.eigvals(C)))[::-1]
    return np.cumsum(eigvals) / eigvals.sum()


def _joined_comp(df_a, df_synth, how):
    return df_a.join(df_synth, on=['part_age', 'cnt_age'], how=how, validate='1:1', suffix='_synth')


# ═════════════════════════════════════════════════════════════════════════════
# Figures
# ═════════════════════════════════════════════════════════════════════════════
def _save(fig, figures_dir, stem, logger, dpi=FIG_DPI) -> list[str]:
    paths = []
    for ext in ('pdf', 'png'):
        path = os.path.join(figures_dir, f'{stem}.{ext}')
        save_figure(fig, path, logger=logger, bbox_inches='tight', dpi=dpi)
        paths.append(path)
    return paths


def plot_overview(df_plot, source_colors, df_snt, figures_dir, logger):
    """Notebook "Plots" cell. Returns (files, stats_lines)."""
    stats = []
    n_surveys = len(df_plot)
    fig = plt.figure(figsize=(16, 6 * (n_surveys + 3)))
    gs = GridSpec(n_surveys + 3, 2, figure=fig)

    # Row 0: synthetic heatmap
    ages = sorted(df_snt['part_age'].unique())
    M_syn_full = to_matrix(df_snt, 'contact_rate')
    ax_hm_syth = fig.add_subplot(gs[0, 0])
    im0 = ax_hm_syth.imshow(M_syn_full, aspect='auto', origin='lower', cmap=COLOR_CONTACTS_HM)
    ax_hm_syth.set_title('Contact rate (SynthPop)')
    ax_hm_syth.set_xlabel('Contact age'); ax_hm_syth.set_ylabel('Participant age')
    ax_hm_syth.set_xticks(range(len(ages))); ax_hm_syth.set_xticklabels(ages, rotation=90)
    ax_hm_syth.set_yticks(range(len(ages))); ax_hm_syth.set_yticklabels(ages)
    ax_hm_syth.grid(False)
    plt.colorbar(im0, ax=ax_hm_syth)

    # Rows 1..N: survey heatmaps + relative error
    ax_scatter = fig.add_subplot(gs[-2, 0])
    mx = df_snt['contact_rate'].max()
    stats.append(f'Overview scatter (normalisation: {NORMALIZE}), all (part_age, cnt_age) bins:')
    for i, (lab, df_d) in enumerate(df_plot.items()):
        col = source_colors[lab]
        df_join = _joined_comp(df_d, df_snt, 'left')
        ages = sorted(df_d['part_age'].unique())
        ax_hm_data = fig.add_subplot(gs[i + 1, 0])
        ax_hm_err = fig.add_subplot(gs[i + 1, 1])

        M_gt = to_matrix(df_join, 'contact_rate')
        M_syn = to_matrix(df_join, 'contact_rate_synth')
        M_err = (M_syn - M_gt) / M_gt

        im = ax_hm_data.imshow(M_gt, aspect='auto', origin='lower', cmap=COLOR_CONTACTS_HM)
        ax_hm_data.set_title(f'Contact rates from {lab}')
        plt.colorbar(im, ax=ax_hm_data)

        im = ax_hm_err.imshow(M_err, aspect='auto', origin='lower', cmap=COLOR_ERRORS_HM, vmin=-1, vmax=1)
        ax_hm_err.set_title(f'Relative error ({lab})')
        plt.colorbar(im, ax=ax_hm_err)

        for ax in [ax_hm_data, ax_hm_err]:
            ax.set_xlabel('cnt_age'); ax.set_ylabel('part_age')
            ax.set_xticks(range(len(ages))); ax.set_xticklabels(ages, rotation=90)
            ax.set_yticks(range(len(ages))); ax.set_yticklabels(ages)
            ax.grid(False)

        r_val, _ = pearsonr(df_join['contact_rate'], df_join['contact_rate_synth'])
        rho_val, _ = spearmanr(df_join['contact_rate'], df_join['contact_rate_synth'])
        ax_scatter.scatter(
            df_join['contact_rate'], df_join['contact_rate_synth'],
            alpha=0.5, s=15, color=col,
            label=f'{lab}  r={r_val:.3f}, ρ={rho_val:.3f}'
        )
        stats.append(f'  {lab:<24} Pearson r = {r_val:.3f}   Spearman rho = {rho_val:.3f}')
        mx = max(mx, df_join['contact_rate'].max())

    lim = mx * 1.05
    ax_scatter.plot([0, lim], [0, lim], '--', lw=1, color='gray', label='y=x')
    ax_scatter.set_xlabel('Contact Rate (GT)')
    ax_scatter.set_ylabel('Synth Contact Rate')
    ax_scatter.set_title('GT vs Synth')
    ax_scatter.legend(fontsize=9)
    ax_scatter.grid(True, ls='--', alpha=0.4)
    ax_scatter.spines[['top', 'right']].set_visible(False)

    # Last row: FOI + cumulative eigenvalues
    ax_foi = fig.add_subplot(gs[-1, 0])
    ax_eigcum = fig.add_subplot(gs[-1, 1])

    ages_snt, foi_snt = compute_foi(df_snt)
    cum_snt = compute_cumulative_eigenvalues(df_snt)
    ax_foi.plot(ages_snt, foi_snt, color=COLOR_SYNTH, lw=2.5, ls='--', label='Synthetic', zorder=5)
    ax_eigcum.plot(range(1, len(cum_snt) + 1), cum_snt, color=COLOR_SYNTH, lw=2.5, ls='--', label='Synthetic', zorder=5)

    stats.append('')
    stats.append('Force of infection (spectral-radius normalised), Pearson r vs synthetic:')
    for lab, df_d in df_plot.items():
        col = source_colors[lab]
        ages_s, foi_s = compute_foi(df_d)
        cum_s = compute_cumulative_eigenvalues(df_d)
        common = sorted(set(ages_s) & set(ages_snt))
        y_s = [foi_s[ages_s.index(a)] for a in common]
        y_snt = [foi_snt[ages_snt.index(a)] for a in common]
        r_foi, _ = pearsonr(y_s, y_snt)
        stats.append(f'  {lab:<24} r = {r_foi:.2f}')
        ax_foi.plot(ages_s, foi_s, color=col, lw=1.8, marker='o', ms=4, label=f'{lab} (r={r_foi:.2f})')
        ax_eigcum.plot(range(1, len(cum_s) + 1), cum_s, color=col, lw=1.8, marker='o', ms=4, label=lab)

    ax_foi.set_xlabel('Age', fontsize=11)
    ax_foi.set_ylabel('Force of Infection (normalized)', fontsize=11)
    ax_foi.set_title('Force of Infection by age group', fontsize=13)
    ax_foi.legend(fontsize=9, framealpha=0.7)
    ax_foi.grid(True, ls='--', alpha=0.4)
    ax_foi.spines[['top', 'right']].set_visible(False)

    ax_eigcum.axhline(y=0.8, color='gray', ls=':', alpha=0.7, label='80% threshold')
    ax_eigcum.axhline(y=0.9, color='gray', ls='-.', alpha=0.7, label='90% threshold')
    ax_eigcum.set_xlabel('Number of eigenvalues', fontsize=11)
    ax_eigcum.set_ylabel('Cumulative explained variance', fontsize=11)
    ax_eigcum.set_title('Cumulative eigenvalue spectrum', fontsize=13)
    ax_eigcum.legend(fontsize=9, framealpha=0.7)
    ax_eigcum.grid(True, ls='--', alpha=0.4)
    ax_eigcum.spines[['top', 'right']].set_visible(False)
    ax_eigcum.set_ylim(0, 1.05)

    stats.append('')
    stats.append('Cumulative eigenvalue spectrum (|eigenvalues| sorted, cumulative share):')
    stats.append(f'  {"Synthetic":<24} ' + ', '.join(f'{v:.3f}' for v in cum_snt))
    for lab, df_d in df_plot.items():
        stats.append(f'  {lab:<24} ' + ', '.join(f'{v:.3f}' for v in compute_cumulative_eigenvalues(df_d)))

    plt.tight_layout()
    files = _save(fig, figures_dir, f'{NATION_ID}_contact_matrices_overview', logger)
    plt.close(fig)
    return files, stats


def plot_linked_scatter(df_plot, source_colors, df_snt, figures_dir, logger):
    """Notebook "GT vs Synth scatter (surveys linked per age-bin)" cell. Returns (files, stats_lines)."""
    stats = ['Linked scatter (bins present in every survey), normalisation: ' + NORMALIZE + ':']
    long_frames = []
    for survey_name, df_survey in df_plot.items():
        joined = df_survey.join(df_snt, on=['part_age', 'cnt_age'], how='inner', validate='1:1', suffix='_synth')
        joined = joined.with_columns(survey=pl.lit(survey_name))
        long_frames.append(joined.select('part_age', 'cnt_age', 'survey', 'contact_rate', 'contact_rate_synth'))
    df_long = pl.concat(long_frames)

    df_wide = df_long.pivot(index=['part_age', 'cnt_age', 'contact_rate_synth'], on='survey', values='contact_rate')
    survey_cols = [c for c in df_wide.columns if c not in ('part_age', 'cnt_age', 'contact_rate_synth')]

    fig, ax = plt.subplots(figsize=(7, 6))

    for row in df_wide.iter_rows(named=True):
        y_val = row['contact_rate_synth']
        xs = [row[c] for c in survey_cols if row[c] is not None]
        if len(xs) >= 2:
            ax.plot(xs, [y_val] * len(xs), color='gray', linewidth=0.8, zorder=1)

    mx = df_long['contact_rate_synth'].max()
    for survey_name in df_plot.keys():
        sub = df_long.filter(pl.col('survey') == survey_name)
        label = survey_name
        parts = []
        r_val, _ = pearsonr(sub['contact_rate'], sub['contact_rate_synth'])
        rho_val, _ = spearmanr(sub['contact_rate'], sub['contact_rate_synth'])
        if PLOT_PEARSON:
            parts.append(f'r={r_val:.3f}')
        if PLOT_SPEARMAN:
            parts.append(f'ρ={rho_val:.3f}')
        if parts:
            label = f'{survey_name}  ' + ', '.join(parts)
        stats.append(f'  {survey_name:<24} Pearson r = {r_val:.3f}   Spearman rho = {rho_val:.3f}')
        ax.scatter(sub['contact_rate'], sub['contact_rate_synth'],
                   color=source_colors[survey_name], alpha=0.7, s=20, zorder=2, label=label)
        mx = max(mx, sub['contact_rate'].max())

    lim = FORCE_LIMS[1] if FORCE_LIMS else mx * 1.05
    if FORCE_LIMS and mx > lim:
        logger.warning(f'Linked scatter: largest value {mx:.2f} exceeds the forced axis limit {lim} '
                       f'(notebook force_lims = {FORCE_LIMS}); some points fall outside the plot.')

    ax.plot([0, lim], [0, lim], '--', color='gray', linewidth=1.2, zorder=1)
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_xlabel('Ref. contact matrix')
    ax.set_ylabel('Copresence synthetic matrix')
    ax.set_title(NATION)
    if SHOW_LEGEND:
        ax.legend(fontsize=9)
    ax.spines['top'].set_visible(not REMOVE_SPINES)
    ax.spines['right'].set_visible(not REMOVE_SPINES)

    plt.tight_layout()
    files = _save(fig, figures_dir, f'{NATION_ID}_contact_matrix_validation', logger, dpi=LINKED_SCATTER_DPI)
    plt.close(fig)
    return files, stats


def correlation_table(survey_registry, source_colors, df_synth):
    """Notebook table cell: Pearson/Spearman of the NON-normalised rebinned matrices.
    Returns (rows_tex, full_tex, rows)."""
    rows = []
    for data_name, enabled, df, _ in survey_registry:
        if not enabled or df is None:
            continue
        data_df = df_synth.select(['part_age', 'cnt_age', 'contact_rate'])
        data_df = data_df.join(df, on=['part_age', 'cnt_age'], suffix='_survey')
        x = data_df['contact_rate_survey'].to_numpy()
        y = data_df['contact_rate'].to_numpy()
        r, _ = pearsonr(x, y)
        rho, _ = spearmanr(x, y)
        color_hex = source_colors.get(data_name, '#000000').lstrip('#')
        rows.append((data_name, r, rho, color_hex))

    color_defs = ''
    for data_name, _, _, color_hex in rows:
        color_defs += f'\\definecolor{{col{data_name}}}{{HTML}}{{{color_hex}}}\n'

    n = len(rows)
    table_rows = ''
    for i, (data_name, r, rho, _) in enumerate(rows):
        nation_cell = f'\\multirow{{{n}}}{{*}}{{{NATION}}}' if i == 0 else ''
        if i < n - 1:
            table_rows += f'{nation_cell} & {data_name} & {r:.2f} & {rho:.2f} \\\\\n\\cline{{2-4}}\n'
        else:
            table_rows += f'{nation_cell} & {data_name} & {r:.2f} & {rho:.2f} \\\\\n'

    full_table = (
        '% --- Color definitions ---\n'
        + color_defs +
        '\n'
        '\\begin{table}[h]\n'
        '\\centering\n'
        '\\renewcommand{\\arraystretch}{1.4}\n'
        '\\caption{Comparison of synthetic contact matrix with reference surveys.}\n'
        '\\label{tab:contact_matrix_validation}\n'
        '\\begin{tabular}{|l|l|c|c|}\n'
        '\\hline\n'
        '\\textbf{Nation} & \\textbf{Dataset} & \\textbf{Pearson\'s $r$} & \\textbf{Spearman\'s $\\rho$} \\\\\n'
        '\\hline\n'
        + table_rows +
        '\\hline\n'
        '\\end{tabular}\n'
        '\\end{table}\n'
    )
    return table_rows, full_table, rows


def plot_legend(survey_registry, figures_dir, logger):
    fig_legend, ax_legend = plt.subplots(figsize=(1, 0.5))
    handles = []
    for data_name, enabled, df, color in survey_registry:
        if not enabled or df is None:
            continue
        handles.append(ax_legend.scatter([], [], label=data_name, color=color))
    ax_legend.legend(handles=handles, loc='center', frameon=False, fontsize=10)
    ax_legend.axis('off')
    files = _save(fig_legend, figures_dir, f'{NATION_ID}_contact_matrix_legend', logger, dpi=LINKED_SCATTER_DPI)
    plt.close(fig_legend)
    return files


# ═════════════════════════════════════════════════════════════════════════════
# Entry point
# ═════════════════════════════════════════════════════════════════════════════
def _write_text(path: str, text: str, logger) -> str:
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        f.write(text)
    logger.info(f'Written {path}')
    return path


def make_contact_figures(contacts_synth: pl.DataFrame, reference_dir: str, figures_dir: str,
                         stats_dir: str, logger) -> list[str]:
    """Contact-matrix validation figures and statistics.

    contacts_synth: part_age, cnt_age, contacts, part_count (single-year ages or 5-year bands, household
    co-presence counts of the synthetic population). reference_dir: the survey matrices
    (see the module docstring). Returns the list of files written.
    """
    os.makedirs(figures_dir, exist_ok=True)
    os.makedirs(stats_dir, exist_ok=True)
    apply_style(logger)
    written = []

    logger.info('Loading reference and synthetic contact matrices...')
    df_polymod, df_prem_2017, df_prem_2020 = load_references(reference_dir, logger)
    df_mistry = load_mistry(reference_dir, logger)
    df_synth = synth_from_contacts(contacts_synth)
    logger.info(f'Contact matrices loaded and rebinned onto age breaks {AGE_BREAK}.')

    survey_registry = [
        ('Mistry et al. (2021)', SURVEY_ENABLED['Mistry'], df_mistry, COLOR_MISTRY),
        ('Prem et al. (2021)', SURVEY_ENABLED['Prem2020'], df_prem_2020, COLOR_PREM2020),
        ('Prem et al. (2017)', SURVEY_ENABLED['Prem2017'], df_prem_2017, COLOR_PREM2017),
        ('Mossong et al. (2008)', SURVEY_ENABLED['Polymod'], df_polymod, COLOR_POLYMOD),
    ]
    df_plot, source_colors = {}, {}
    for name, enabled, df, color in survey_registry:
        if not enabled or df is None:
            continue
        df_plot[name] = normalize_df(df, NORMALIZE)
        source_colors[name] = color
    df_snt = normalize_df(df_synth, NORMALIZE)

    # Rebinned matrices, for reference
    rebinned = pl.concat([
        df.with_columns(source=pl.lit(name)).select('source', 'part_age', 'cnt_age', 'contact_rate', 'part_count')
        .with_columns(pl.col('part_age').cast(pl.Int64), pl.col('cnt_age').cast(pl.Int64),
                      pl.col('part_count').cast(pl.Float64))
        for name, df in [('Synthetic', df_synth)] + [(n, d) for n, _, d, _ in survey_registry if d is not None]
    ])
    path = os.path.join(stats_dir, f'{NATION_ID}_contact_matrices_rebinned.csv')
    rebinned.write_csv(path)
    logger.info(f'Written {path}')
    written.append(path)

    logger.info('Plotting contact-matrix overview...')
    files, stats_overview = plot_overview(df_plot, source_colors, df_snt, figures_dir, logger)
    written += files
    logger.info('Contact-matrix overview done.')

    logger.info('Plotting linked GT vs synthetic scatter...')
    files, stats_linked = plot_linked_scatter(df_plot, source_colors, df_snt, figures_dir, logger)
    written += files
    logger.info('Linked scatter done.')

    logger.info('Building correlation table and legend...')
    table_rows, full_table, rows = correlation_table(survey_registry, source_colors, df_synth)
    written.append(_write_text(os.path.join(stats_dir, f'{NATION_ID}_contact_matrix_validation_table_rows.tex'),
                               table_rows, logger))
    written.append(_write_text(os.path.join(stats_dir, f'{NATION_ID}_contact_matrix_validation_table.tex'),
                               full_table, logger))
    written += plot_legend(survey_registry, figures_dir, logger)

    lines = [f'CONTACT MATRIX VALIDATION ({NATION})',
             f'Age breaks: {AGE_BREAK}  (reference surveys redistributed: {REDISTRIBUTE_REFERENCE_SURVEYS})',
             '',
             'Correlation table (non-normalised rebinned matrices, as in the LaTeX table):']
    lines += [f'  {name:<24} Pearson r = {r:.3f}   Spearman rho = {rho:.3f}' for name, r, rho, _ in rows]
    lines += [''] + stats_overview + [''] + stats_linked
    text = '\n'.join(lines) + '\n'
    for line in lines:
        logger.info(line)
    written.append(_write_text(os.path.join(stats_dir, f'{NATION_ID}_contact_matrix_stats.txt'), text, logger))
    logger.info('Correlation table and legend done.')
    return written
