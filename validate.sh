#!/usr/bin/env bash
# validate.sh — validate a SIESTA synthetic population against its country's ground truth.
#
# Usage:
#   bash validate.sh COUNTRY SYNTHPOP_DIR [--output-dir DIR] [--subset CODES] [--figures-only]
#
#   COUNTRY        italy | france | spain   (also ita / fra / spa)
#   SYNTHPOP_DIR   folder where the country's zips were expanded. It is searched recursively:
#                    italy   *_synth_pop.parquet                  (population_italy.zip)
#                    france  Population_synthetique_dep_*.parquet (population_france.zip)
#                            + buildings_*.parquet                (buildings_france.zip, for the Paris map)
#                    spain   province_*_population.parquet        (population_spain.zip)
#   --output-dir   default: output/<country> next to this script
#   --subset       comma-separated province / département codes, for a quick test only
#   --figures-only skip step 1 and redraw the figures from OUTPUT_DIR/datasets
#
# Steps:
#   1. code/build_datasets.py  synthetic population + ground_truth/<country> -> OUTPUT_DIR/datasets
#   2. code/make_figures.py    datasets -> OUTPUT_DIR/figures (pdf + png) and OUTPUT_DIR/stats
#   3. pdfunite (if installed) all figures -> OUTPUT_DIR/<id>_validation.pdf
#
# Python: the venv in .venv next to this script if present, else python3 on PATH
# (install the packages in requirements.txt).

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE="$ROOT/code"

usage() { sed -n '2,24p' "$0"; }
if [[ $# -lt 1 || "$1" == -h || "$1" == --help ]]; then usage; exit 0; fi

COUNTRY="$1"; shift
SYNTHPOP_DIR=""
OUTPUT_DIR=""
SUBSET=""
FIGURES_ONLY=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --output-dir)   OUTPUT_DIR="$2"; shift 2 ;;
        --subset)       SUBSET="$2"; shift 2 ;;
        --figures-only) FIGURES_ONLY=1; shift ;;
        -h|--help)      usage; exit 0 ;;
        -*)             echo "Unknown option $1" >&2; exit 1 ;;
        *)              SYNTHPOP_DIR="$1"; shift ;;
    esac
done

case "$COUNTRY" in
    italy|ita|it)  COUNTRY=italy;  ID=ita ;;
    france|fra|fr) COUNTRY=france; ID=fra ;;
    spain|spa|es)  COUNTRY=spain;  ID=spa ;;
    *) echo "Unknown country '$COUNTRY': use italy, france or spain." >&2; exit 1 ;;
esac
if (( ! FIGURES_ONLY )) && [[ -z "$SYNTHPOP_DIR" ]]; then
    echo "Missing SYNTHPOP_DIR." >&2; usage; exit 1
fi
if [[ ! -d "$ROOT/ground_truth/$COUNTRY" ]]; then
    echo "Ground truth not found: $ROOT/ground_truth/$COUNTRY" >&2; exit 1
fi
if [[ "$COUNTRY" == spain && ! -f "$ROOT/ground_truth/spain/census/spa_age_pyramid_real.csv" ]]; then
    echo "The Spain ground truth is downloaded from INE, not distributed. Build it first with:" >&2
    echo "    bash $ROOT/get_ground_truth/spa/get_spain_ground_truth.sh" >&2
    exit 1
fi
OUTPUT_DIR="${OUTPUT_DIR:-$ROOT/output/$COUNTRY}"
mkdir -p "$OUTPUT_DIR"
OUTPUT_DIR="$(cd "$OUTPUT_DIR" && pwd)"

if [[ -f "$ROOT/.venv/bin/activate" ]]; then
    # shellcheck disable=SC1091
    source "$ROOT/.venv/bin/activate"
fi

fmt_time() { printf '%02d:%02d:%02d' $(($1 / 3600)) $(($1 % 3600 / 60)) $(($1 % 60)); }
log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] [validate] $*"; }
T0=$SECONDS
log "Country $COUNTRY, output $OUTPUT_DIR"

if (( ! FIGURES_ONLY )); then
    rm -f "$OUTPUT_DIR/${ID}_validation.log"   # a full run starts a fresh log
    log "START  1. datasets <- $SYNTHPOP_DIR"
    t=$SECONDS
    python3 "$CODE/build_datasets.py" "$COUNTRY" "$SYNTHPOP_DIR" --output-dir "$OUTPUT_DIR" \
        --ground-truth-dir "$ROOT/ground_truth" ${SUBSET:+--subset "$SUBSET"}
    log "END    1. datasets (took $(fmt_time $((SECONDS - t))))"
fi

log "START  2. figures and statistics"
t=$SECONDS
STATUS=0
python3 "$CODE/make_figures.py" "$COUNTRY" --output-dir "$OUTPUT_DIR" --ground-truth-dir "$ROOT/ground_truth" \
    || STATUS=$?
log "END    2. figures and statistics (took $(fmt_time $((SECONDS - t))))"

if command -v pdfunite >/dev/null; then
    PAGES=()
    for stem in population_error_map age_household_error od_flow od_flow_heatmap \
                contact_matrices_overview contact_matrix_validation domain_check; do
        [[ -f "$OUTPUT_DIR/figures/${ID}_$stem.pdf" ]] && PAGES+=("$OUTPUT_DIR/figures/${ID}_$stem.pdf")
    done
    if (( ${#PAGES[@]} )); then
        pdfunite "${PAGES[@]}" "$OUTPUT_DIR/${ID}_validation.pdf"
        log "Merged ${#PAGES[@]} figures -> $OUTPUT_DIR/${ID}_validation.pdf"
    fi
fi

if (( STATUS )); then
    log "Done in $(fmt_time $((SECONDS - T0))), but some figures failed (see $OUTPUT_DIR/${ID}_validation.log)."
    exit "$STATUS"
fi
log "All done in $(fmt_time $((SECONDS - T0))). Figures in $OUTPUT_DIR/figures, statistics in $OUTPUT_DIR/stats."
