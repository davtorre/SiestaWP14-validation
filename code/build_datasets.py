#!/usr/bin/env python3
"""
build_datasets.py — step 1 of validate.sh: synthetic population + ground truth -> comparison datasets.

Usage
-----
    python3 build_datasets.py COUNTRY SYNTHPOP_DIR --output-dir DIR [--ground-truth-dir DIR] [--subset CODES]

    COUNTRY           italy | france | spain
    SYNTHPOP_DIR      folder where the country's zips were expanded; searched recursively, so it may
                      be the population folder itself or its parent (France: the parent, so that
                      buildings/ is found too)
    --output-dir      the datasets go to OUTPUT_DIR/datasets, the log to OUTPUT_DIR/<id>_validation.log
    --ground-truth-dir  default: ground_truth/ next to code/
    --subset          comma-separated province / département codes, for a quick test only
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from validation_lib.countries import get_country  # noqa: E402
from validation_lib.datasets import build_datasets  # noqa: E402
from validation_lib.log_utils import Yapper, configure_logging  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('country')
    p.add_argument('synthpop_dir')
    p.add_argument('--output-dir', required=True)
    p.add_argument('--ground-truth-dir', default=os.path.join(os.path.dirname(HERE), 'ground_truth'))
    p.add_argument('--subset', default=None)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    country = get_country(args.country)
    output_dir = os.path.abspath(args.output_dir)
    os.makedirs(output_dir, exist_ok=True)
    logger = configure_logging(log_file=os.path.join(output_dir, f'{country.id}_validation.log'),
                               logger_name=f'{country.id}_datasets')
    logger.info(f'Country:               {country.name}')
    logger.info(f'Synthetic population:  {os.path.abspath(args.synthpop_dir)}')
    logger.info(f'Ground truth:          {os.path.join(os.path.abspath(args.ground_truth_dir), country.key)}')
    subset = [s.strip() for s in args.subset.split(',') if s.strip()] if args.subset else None
    yapper = Yapper(logger=logger)
    yapper.start('Building the comparison datasets...')
    build_datasets(country, os.path.abspath(args.ground_truth_dir), os.path.abspath(args.synthpop_dir),
                   os.path.join(output_dir, 'datasets'), logger, subset=subset)
    yapper.end('Comparison datasets built.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
