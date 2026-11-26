"""Logging and I/O helpers (configure_logging, Yapper, yapper_wrapper, read_dataframe,
save_dataframe, save_figure), copied verbatim from SiestaWP14/code/utils/utils.py.
Only the settings/paths imports were removed so the package is self-contained."""
import logging
import os
import pickle
import time
from logging.handlers import RotatingFileHandler
from typing import Optional

import geopandas as gpd
import numpy as np
import polars as pl
from tqdm.auto import tqdm

# Configure logging
def configure_logging(log_file: Optional[str] = '', 
                      level: str = 'info',
                    logger_name: Optional[str] = None):
    """Set up logging with both console and file output    
    Args:
        log_file: Path to log file (None disables file logging)
        level: Minimum log level ('debug', 'info', 'warning', 'error')
    Returns:
        Configured logger instance
    """

    # Get the specified logger or root logger
    logger = logging.getLogger(logger_name) if logger_name else logging.getLogger()
    
    # Set up the root logger
    log_levels = {
    'debug': logging.DEBUG,
    'info': logging.INFO,
    'warning': logging.WARNING,
    'error': logging.ERROR
    }
    level = log_levels.get(level.lower(), logging.CRITICAL)
    logger.setLevel(level)
    
    # Clear existing handlers only for this logger
    logger.handlers.clear()
    
    # Prevent propagation to parent loggers if not root
    if logger_name:
        logger.propagate = False
    
    # Create formatter
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s', datefmt='%Y-%m-%d %H:%M:%S')
    
    # File handler (if specified)
    if log_file not in (None, ''):
        file_handler = RotatingFileHandler(
            log_file, maxBytes=1e6, backupCount=3, encoding='utf-8'
        )
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    
    # Console handler (using tqdm.write)
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    console_handler.emit = lambda record: tqdm.write(console_handler.format(record))
    
    logger.addHandler(console_handler)

    # Log configuration using the configured logger
    logger.info(f"Logging level set to {logging.getLevelName(logger.level)}")
    if log_file not in (None, ''):
        logger.info(f"Logging to file {log_file}")
    
    return logger
utils_logger = configure_logging(logger_name = 'utils_logger', level = 'warning')
class Yapper:
    def __init__(self, logger = None, verbose = True):
        self.logger = logger
        if logger is None and verbose is True:
            self.logger = utils_logger
            self.logger.setLevel(logging.INFO)
        if logger is None and verbose is False:
            self.logger = utils_logger
            self.logger.setLevel(logging.WARNING)
        self.start_time = None
    def start(self, message = 'Done.'):
        if message != '': self.logger.info(message)
        self.start_time = time.time()
    def end(self, message = 'Done.'):
        if self.start_time is None:
            return 1
        delta_t = time.time() - self.start_time
        if delta_t < 1e-3:  # Less than 1 millisecond
            time_str = f"{delta_t * 1e6:.3f} μs"
        elif delta_t < 1:  # Less than 1 second
            time_str = f"{delta_t * 1e3:.3f} ms"
        elif delta_t < 60:  # Less than 1 minute
            time_str = f"{delta_t:.3f} s"
        else:  # 1 minute or more - format as hh:mm:ss.mmm
            hours = int(delta_t // 3600)
            minutes = int((delta_t % 3600) // 60)
            seconds = delta_t % 60
            time_str = f"{hours:02d}:{minutes:02d}:{seconds:06.3f}"
        self.logger.info(f"{message} Took {time_str}")
        return 0
    
utils_yapper = Yapper(logger = utils_logger)

def yapper_wrapper(logger, start_msg=None, end_msg=None):
    def decorator(func):
        def wrapper(*args, **kwargs):
            start_message = start_msg if start_msg else f'Starting {func.__name__}...'
            end_message = end_msg if end_msg else f'Processing in {func.__name__} done.'
            func_yapper = Yapper(logger=logger)
            func_yapper.start(start_message)
            ret = func(*args, **kwargs)
            func_yapper.end(end_message)
            return ret
        return wrapper
    return decorator


def read_dataframe(path, logger = None, verbose = False, return_polars = True, **kwargs):
    if logger is None and verbose is True:
        logger = utils_logger
        logger.setLevel(logging.INFO)
    if logger is None and verbose is False:
        logger = utils_logger
        logger.setLevel(logging.WARNING)
    logger.info(f"Reading data from {path}")
    # Check if the file exists
    _start_time = time.time()
    if not os.path.exists(path):
        raise ValueError(f"File not found: {path}")
    # Read the file according to the extension and return
    ext = os.path.splitext(path)[1]
    if ext in ('.pkl', '.pickle'):
        with open(path, 'rb') as f:
            obj = pickle.load(f)
        if isinstance(obj, pl.DataFrame):
            df = obj
        else:
            raise TypeError(
                f"Pickle file {path} contains {type(obj).__name__}, not a polars DataFrame. "
                "Convert to .parquet format first."
            )
    elif ext in ('.csv', '.txt'):
        df = pl.read_csv(path, **kwargs)
    elif ext == '.parquet':
        df = pl.read_parquet(path, **kwargs)
    elif ext == '.h5':
        raise NotImplementedError(
            "HDF5 reading requires pandas, which has been removed. Convert data to .parquet format."
        )
    elif ext in ('.xlsx', '.xls'):
        df = pl.read_excel(path, **kwargs)
    elif ext in ('.shp', '.shx', '.dbf', '.prj'):
        _start_time_pl = time.time()
        logger.info(f"Reading shapefile via geopandas...")
        gdf = gpd.read_file(path, **kwargs)
        if not return_polars:
            logger.info(f"Shapefile read in {time.time() - _start_time_pl:.2f}s")
            logger.info(f"Data read in {time.time() - _start_time:.2f}s")
            return gdf
        logger.info(f"Converting shapefile to Polars...")
        geom_types = gdf.geometry.geom_type.dropna().unique()
        all_points = set(geom_types) <= {'Point'}
        attr_df = gdf.drop(columns='geometry')
        df = pl.DataFrame({col: attr_df[col].values for col in attr_df.columns})
        if all_points:
            df = df.with_columns(
                pl.Series('_LAT_RECOVERED', gdf.geometry.y.values),
                pl.Series('_LON_RECOVERED', gdf.geometry.x.values),
            )
        else:
            df = df.with_columns(
                pl.Series('geometry_wkt', gdf.geometry.to_wkt().values),
            )
        logger.info(f"Shapefile converted to Polars in {time.time() - _start_time_pl:.2f}s")
    else:
        raise ValueError(f"Unsupported file format: {ext}")
    logger.info(f"Data read in {time.time() - _start_time:.2f}s")
    return df


def save_dataframe(df, path, logger = None, verbose = False, **kwargs):
    if logger is None and verbose is True:
        logger = utils_logger
        logger.setLevel(logging.INFO)

    if logger is None and verbose is False:
        logger = utils_logger
        logger.setLevel(logging.WARNING)
    
    utils_yapper = Yapper(logger=logger)
    # Check if the directory exists
    if not os.path.exists(os.path.dirname(path)):
        # Create directory
        os.makedirs(os.path.dirname(path))
        logger.warning(f"In save_dataframe, created directory {os.path.dirname(path)}")
    utils_yapper.start(f"Saving data to {path}")

    # Save the file according to the extension
    ext = os.path.splitext(path)[1]
    try:
        if ext in ('.pkl', '.pickle'):
            with open(path, 'wb') as f:
                pickle.dump(df, f)

        elif ext == '.csv':
            df.write_csv(path, **kwargs)

        elif ext == '.parquet':
            df.write_parquet(path, **kwargs)

        elif ext in ('.xlsx', '.xls'):
            df.write_excel(path, **kwargs)

        elif ext == '.h5':
            raise NotImplementedError(
                "HDF5 writing requires pandas, which has been removed. Use .parquet format instead."
            )

        elif ext == '.npy':
            df_to_save = df.to_numpy() if isinstance(df, pl.DataFrame) else df
            np.save(path, df_to_save)

        elif ext == '.npz':
            if isinstance(df, dict):
                np.savez_compressed(path, **df)
            else:
                df_to_save = df.to_numpy() if isinstance(df, pl.DataFrame) else df
                np.savez_compressed(path, data=df_to_save)

        else:
            logger.error(f"Unsupported file format: {ext}. Saving data to {path} failed.")
            return 1

        size_bytes = os.path.getsize(path)
        if size_bytes < 1024:
            size_str = f"{size_bytes} B"
        elif size_bytes < 1024 ** 2:
            size_str = f"{size_bytes / 1024:.1f} KB"
        elif size_bytes < 1024 ** 3:
            size_str = f"{size_bytes / 1024**2:.1f} MB"
        else:
            size_str = f"{size_bytes / 1024**3:.2f} GB"
        utils_yapper.end(f"Data saved to {path} ({size_str}).")
        return 0 # Return 0 on success

    except Exception as e:
        logger.error(f"An error occurred while saving to {path}: {e}")
        return 1

def save_figure(fig, path, logger = None, verbose = False, **kwargs):
    """Matplotlib counterpart of save_dataframe: creates the directory if
    needed, saves `fig` (format from the extension, kwargs to fig.savefig)
    and logs where it went, its size and how long it took."""
    if logger is None and verbose is True:
        logger = utils_logger
        logger.setLevel(logging.INFO)
    if logger is None and verbose is False:
        logger = utils_logger
        logger.setLevel(logging.WARNING)

    fig_yapper = Yapper(logger=logger)
    if os.path.dirname(path) and not os.path.exists(os.path.dirname(path)):
        os.makedirs(os.path.dirname(path))
        logger.warning(f"In save_figure, created directory {os.path.dirname(path)}")
    fig_yapper.start(f"Saving figure to {path}")
    try:
        fig.savefig(path, **kwargs)
    except Exception as e:
        logger.error(f"An error occurred while saving figure to {path}: {e}")
        return 1
    size_bytes = os.path.getsize(path)
    if size_bytes < 1024 ** 2:
        size_str = f"{size_bytes / 1024:.1f} KB"
    else:
        size_str = f"{size_bytes / 1024**2:.1f} MB"
    fig_yapper.end(f"Figure saved to {path} ({size_str}).")
    return 0

