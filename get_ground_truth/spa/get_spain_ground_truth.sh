#!/usr/bin/env bash
# Download the INE source files and build the INE part of ground_truth/spain/.
#
#   bash get_spain_ground_truth.sh [--download-dir DIR] [--output-dir DIR] [--keep-downloads]
#
# --download-dir   where the INE files are saved (default: downloads/ next to this script);
#                  files already there are not downloaded again
# --output-dir     default: ground_truth/spain/ of this repository
# --keep-downloads keep the ~900 MB of INE files once the ground truth is built (default: delete)
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
DOWNLOAD_DIR="$HERE/downloads"
OUTPUT_DIR="$ROOT/ground_truth/spain"
KEEP=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --download-dir) DOWNLOAD_DIR="$2"; shift 2 ;;
        --output-dir)   OUTPUT_DIR="$2"; shift 2 ;;
        --keep-downloads) KEEP=1; shift ;;
        -h|--help) sed -n '2,10p' "$0"; exit 0 ;;
        *) echo "Unknown argument: $1" >&2; exit 2 ;;
    esac
done

if [[ -f "$ROOT/.venv/bin/activate" ]]; then
    # shellcheck disable=SC1091
    source "$ROOT/.venv/bin/activate"
fi

python3 "$HERE/download_ine.py" --download-dir "$DOWNLOAD_DIR"
python3 "$HERE/build_ground_truth.py" --download-dir "$DOWNLOAD_DIR" --output-dir "$OUTPUT_DIR"

if [[ $KEEP -eq 0 ]]; then
    rm -f "$DOWNLOAD_DIR"/ine_68520.csv "$DOWNLOAD_DIR"/ine_65031.csv "$DOWNLOAD_DIR"/ech_datos_2020.zip \
          "$DOWNLOAD_DIR"/movilidad_cotidiana_enero_noviembre_2021.zip "$DOWNLOAD_DIR"/seccionado_2026.zip
    rmdir "$DOWNLOAD_DIR" 2>/dev/null || true
    echo "[get_spain_ground_truth] INE downloads deleted (use --keep-downloads to keep them)"
fi
