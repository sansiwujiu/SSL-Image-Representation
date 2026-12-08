"""Logging convention shared by every entry point, maintained by member 1.

Each run writes one line-per-event log under ``results/logs/`` next to the
console output, so an experiment can be audited after the terminal is gone.
Paths are resolved against the project root, never hard-coded to a drive.
"""

from __future__ import annotations

import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
LOG_FORMAT = "%(asctime)s | %(levelname)-7s | %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def resolve_log_dir(log_dir: str | Path = "results/logs") -> Path:
    """Turn a config-relative log directory into an absolute path under the project root."""
    path = Path(log_dir)
    return path if path.is_absolute() else PROJECT_ROOT / path


def build_logger(
    name: str,
    log_dir: str | Path = "results/logs",
    level: int = logging.INFO,
    to_file: bool = True,
) -> logging.Logger:
    """Create a logger that writes to the console and to ``results/logs/{name}_*.log``.

    Args:
        name: Run identifier, e.g. ``"pretrain_ae_seed42"``.
        log_dir: Directory for the log file, relative to the project root.
        level: Minimum level to emit.
        to_file: Disable to keep a console-only logger, handy in unit tests.

    Returns:
        A configured logger. Repeated calls with the same name reuse it without
        stacking duplicate handlers.
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.propagate = False

    formatter = logging.Formatter(LOG_FORMAT, datefmt=DATE_FORMAT)

    if not any(isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler)
               for h in logger.handlers):
        stream = logging.StreamHandler(stream=sys.stdout)
        stream.setFormatter(formatter)
        logger.addHandler(stream)

    if to_file and not any(isinstance(h, logging.FileHandler) for h in logger.handlers):
        directory = resolve_log_dir(log_dir)
        directory.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        handler = logging.FileHandler(directory / f"{name}_{stamp}.log", encoding="utf-8")
        handler.setFormatter(formatter)
        logger.addHandler(handler)

    return logger


def log_run_header(logger: logging.Logger, **fields: Any) -> None:
    """Print the run identity on one line, e.g. method/seed/label_ratio."""
    parts = " ".join(f"{key}={value}" for key, value in fields.items())
    logger.info("run %s", parts)


def log_metrics(logger: logging.Logger, prefix: str, metrics: dict[str, Any]) -> None:
    """Print a metric dict rounded for readability, e.g. ``epoch 1 | loss=0.5321 acc=0.8100``."""
    formatted = []
    for key, value in metrics.items():
        formatted.append(f"{key}={value:.4f}" if isinstance(value, float) else f"{key}={value}")
    logger.info("%s | %s", prefix, " ".join(formatted))
