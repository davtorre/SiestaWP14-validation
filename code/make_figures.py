#!/usr/bin/env python3
"""
make_figures.py — step 2 of validate.sh: comparison datasets -> figures and statistics.

Usage
-----
    python3 make_figures.py COUNTRY --output-dir DIR [--ground-truth-dir DIR]

    Reads OUTPUT_DIR/datasets (written by build_datasets.py) and writes OUTPUT_DIR/figures
    (<id>_*.pdf + .png) and OUTPUT_DIR/stats (<id>_*.txt / .tex). The ground truth is read only
    for the region shapes and the contact-matrix references.

Figures: domain_check, age_household_error, od_flow, od_flow_heatmap, population_error_map,
contact_matrices_overview, contact_matrix_validation, contact_matrix_legend.
A figure that fails is logged and skipped; the exit code is then 1.
"""
import argparse
import os
import sys
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from validation_lib import contact_figures, results_figures  # noqa: E402
from validation_lib.countries import get_country  # noqa: E402
from validation_lib.datasets import gt_path, load_datasets  # noqa: E402
from validation_lib.log_utils import Yapper, configure_logging  # noqa: E402
from validation_lib.style import apply_style  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('country')
    p.add_argument('--output-dir', required=True)
    p.add_argument('--ground-truth-dir', default=os.path.join(os.path.dirname(HERE), 'ground_truth'))
    return p.parse_args()


def main() -> int:
    args = parse_args()
    country = get_country(args.country)
    output_dir = os.path.abspath(args.output_dir)
    gt_dir = os.path.abspath(args.ground_truth_dir)
    figures_dir, stats_dir = os.path.join(output_dir, 'figures'), os.path.join(output_dir, 'stats')
    for d in (figures_dir, stats_dir):
        os.makedirs(d, exist_ok=True)
    logger = configure_logging(log_file=os.path.join(output_dir, f'{country.id}_validation.log'),
                               logger_name=f'{country.id}_figures')
    results_figures.set_country(country)
    contact_figures.set_country(country)
    apply_style(logger)

    data = load_datasets(country, os.path.join(output_dir, 'datasets'), logger)
    failed, written = [], []

    def run(name, func, *fargs):
        step = Yapper(logger=logger)
        step.start(f'Figure: {name}...')
        try:
            out = func(*fargs)
            step.end(f'Figure: {name} done.')
            return out
        except Exception:
            logger.error(f'Figure: {name} FAILED:\n{traceback.format_exc()}')
            failed.append(name)
            return None

    written += run('domain check', results_figures.domain_check, data, figures_dir, stats_dir, logger) or []
    written += run('age pyramid + household size', results_figures.age_household_error,
                   data, figures_dir, stats_dir, logger) or []
    out = run('OD flow', results_figures.od_flow, data, figures_dir, stats_dir, logger)
    if out is not None:
        od_files, od_df = out
        written += od_files
        written += run('OD flow heatmap', results_figures.od_flow_heatmap, od_df, figures_dir, logger) or []
    else:
        failed.append('OD flow heatmap (needs OD flow)')
    if data['area'] is not None:
        written += run('region + city population error map', results_figures.population_error_map, data,
                       gt_path(gt_dir, country, 'geography', country.region_shape),
                       figures_dir, stats_dir, logger) or []
    else:
        logger.warning('No area dataset: population error map skipped.')
    written += run('contact matrices', contact_figures.make_contact_figures, data['contacts'],
                   gt_path(gt_dir, country, 'contact_matrices'), figures_dir, stats_dir, logger) or []

    logger.info(f'{len(written)} files written to {figures_dir} and {stats_dir}.')
    if failed:
        logger.error(f'{len(failed)} figure(s) failed: {", ".join(failed)}')
        return 1
    logger.info('All figures done.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
