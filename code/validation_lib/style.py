"""Matplotlib setup: the "Matplotlib setup" cell of SIESTA_Results_Collection.ipynb /
SIESTA_Contact_Matrices_v2.ipynb, with the notebook's selected options
(font_family = 'Liberation Sans (clean)', global_font_scale = 1.75,
title_style = 'Bold (default)', REMOVE_TOP_RIGHT_SPINE = False).

Liberation Sans is bundled in code/validation_lib/fonts (SIL Open Font License 1.1, see
fonts/LICENSE) and registered at start-up. If it cannot be loaded, DejaVu Sans is used instead (and a warning
is logged), so matplotlib does not emit one findfont warning per text element.
"""
import logging
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt

FONT_FAMILY = 'Liberation Sans'
FALLBACK_FONT_FAMILY = 'DejaVu Sans'
GLOBAL_FONT_SCALE = 1.75
REMOVE_TOP_RIGHT_SPINE = False


FONTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fonts')


def _register_bundled_fonts() -> None:
    """Register the Liberation Sans files shipped in code/validation_lib/fonts (SIL OFL 1.1),
    so the figures match the notebook without a system-wide font install."""
    for name in sorted(os.listdir(FONTS_DIR)) if os.path.isdir(FONTS_DIR) else []:
        if name.lower().endswith('.ttf'):
            fm.fontManager.addfont(os.path.join(FONTS_DIR, name))


def apply_style(logger: logging.Logger | None = None) -> None:
    _register_bundled_fonts()
    available = {f.name for f in fm.fontManager.ttflist}
    family = FONT_FAMILY
    if FONT_FAMILY not in available:
        family = FALLBACK_FONT_FAMILY
        if logger is not None:
            logger.warning(f'Font "{FONT_FAMILY}" not installed: using "{FALLBACK_FONT_FAMILY}". '
                           f'Install Liberation Sans to match the notebook figures exactly.')
    plt.rcParams.update({
        'font.family':      family,
        'mathtext.fontset': 'dejavusans',
    })
    title_weight = 'bold'
    fig_weight = 'bold'
    plt.rcParams.update({
        # --- Figure background ---
        'figure.facecolor':      '#ffffff',
        'axes.facecolor':        '#f8f8f8',

        # --- Title styling ---
        'axes.titlesize':     15 * GLOBAL_FONT_SCALE,
        'axes.titleweight':   title_weight,
        'axes.titlepad':      12,
        'figure.titlesize':   17 * GLOBAL_FONT_SCALE,
        'figure.titleweight': fig_weight,

        # --- Axis labels ---
        'axes.labelsize':     12 * GLOBAL_FONT_SCALE,
        'axes.labelweight':   'normal',
        'axes.labelpad':      8,

        # --- Tick labels ---
        'xtick.labelsize':    10 * GLOBAL_FONT_SCALE,
        'ytick.labelsize':    10 * GLOBAL_FONT_SCALE,

        # --- Legend ---
        'legend.fontsize':       10 * GLOBAL_FONT_SCALE,
        'legend.title_fontsize': 11 * GLOBAL_FONT_SCALE,
        'legend.framealpha':     0.85,
        'legend.edgecolor':      '#cccccc',
        'legend.borderpad':      0.6,

        # --- Grid ---
        'axes.grid':             True,
        'grid.color':            '#dddddd',
        'grid.linewidth':        0.8,
        'grid.alpha':            0.7,

        # --- Lines ---
        'lines.linewidth':       2.0,
        'lines.markersize':      6,

        # --- Spines ---
        'axes.spines.top':    not REMOVE_TOP_RIGHT_SPINE,
        'axes.spines.right':  not REMOVE_TOP_RIGHT_SPINE,

        # --- Layout ---
        'figure.dpi':            120,
        'figure.autolayout':     True,
    })
