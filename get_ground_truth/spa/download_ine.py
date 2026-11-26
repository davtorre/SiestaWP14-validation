#!/usr/bin/env python3
"""
download_ine.py — download, from the INE website, the raw files behind the Spain ground truth.

INE asked that its data are downloaded from its website rather than redistributed: this script
fetches the original files, unchanged, and build_ground_truth.py turns them into
ground_truth/spain/. Files already in DOWNLOAD_DIR are kept (use --force to download them again).

    file in DOWNLOAD_DIR                              INE source                          size
    ine_68520.csv                                     Table 68520, population by single   ~31 MB
                                                      year of age, sex and province
                                                      (Estadística Continua de Población)
    ine_65031.csv                                     Table 65031, population by sex and  ~250 MB
                                                      country of birth, by census section
                                                      (Padrón 2025)
    ech_datos_2020.zip                                Encuesta Continua de Hogares 2020,  ~27 MB
                                                      household microdata
    movilidad_cotidiana_enero_noviembre_2021.zip      Experimental statistics: daily      ~510 MB
                                                      mobility from mobile phones, 2021
    seccionado_2026.zip                               Census-section boundaries,          ~65 MB
                                                      1 January 2026 (ETRS89 UTM 30N)

The data are CC BY 4.0 (INE legal notice, https://www.ine.es/aviso_legal):
"Fuente: Sitio web del INE: www.ine.es".

Usage
-----
    python3 download_ine.py [--download-dir DIR] [--only NAME ...] [--force]
"""
import argparse
import os
import sys
import time

import requests

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DOWNLOAD_DIR = os.path.join(HERE, 'downloads')

# name in DOWNLOAD_DIR -> URL
SOURCES = {
    'ine_68520.csv': 'https://www.ine.es/jaxiT3/files/t/es/csv_bdsc/68520.csv?nocab=1',
    'ine_65031.csv': 'https://www.ine.es/jaxiT3/files/t/csv_bdsc/65031.csv',
    'ech_datos_2020.zip': 'https://www.ine.es/ftp/microdatos/ech/datos_2020.zip',
    'movilidad_cotidiana_enero_noviembre_2021.zip':
        'https://ine.es/experimental/movilidad/movilidad_cotidiana_enero_noviembre_2021.zip',
    'seccionado_2026.zip': 'https://www.ine.es/prodyser/cartografia/seccionado_2026.zip',
}

HEADERS = {'User-Agent': 'Mozilla/5.0 (siesta-validation ground-truth downloader)'}


def log(msg: str) -> None:
    print(f'[download_ine] {msg}', flush=True)


def download(url: str, dest: str, retries: int = 3, chunk_size: int = 1 << 20) -> None:
    """Stream url to dest through a .part file, so an interrupted download never looks complete."""
    part = dest + '.part'
    for attempt in range(1, retries + 1):
        try:
            with requests.get(url, stream=True, timeout=(30, 600), headers=HEADERS) as r:
                r.raise_for_status()
                total = int(r.headers.get('Content-Length', 0))
                done = 0
                with open(part, 'wb') as fh:
                    for chunk in r.iter_content(chunk_size):
                        fh.write(chunk)
                        done += len(chunk)
                        if sys.stdout.isatty():
                            msg = f'{done / 1e6:7.1f} MB' + (f' / {total / 1e6:.1f} MB' if total else '')
                            print(f'\r    {msg}', end='', flush=True)
                if sys.stdout.isatty():
                    print()
            if total and done != total:
                raise IOError(f'incomplete download: {done:,} of {total:,} bytes')
            os.replace(part, dest)
            log(f'  {os.path.basename(dest)}: {done / 1e6:.1f} MB')
            return
        except (requests.RequestException, IOError) as e:
            if os.path.exists(part):
                os.remove(part)
            if attempt == retries:
                raise SystemExit(f'Download of {url} failed after {retries} attempts: {e}')
            log(f'  attempt {attempt} failed ({e}); retrying in {10 * attempt} s')
            time.sleep(10 * attempt)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--download-dir', default=DEFAULT_DOWNLOAD_DIR)
    p.add_argument('--only', nargs='+', choices=sorted(SOURCES), help='Download only these files.')
    p.add_argument('--force', action='store_true', help='Download again files already present.')
    args = p.parse_args()

    os.makedirs(args.download_dir, exist_ok=True)
    for name in args.only or SOURCES:
        dest = os.path.join(args.download_dir, name)
        if os.path.exists(dest) and not args.force:
            log(f'{name}: already present, skipped')
            continue
        log(f'{name} <- {SOURCES[name]}')
        download(SOURCES[name], dest)
    log(f'Done -> {args.download_dir}')


if __name__ == '__main__':
    main()
