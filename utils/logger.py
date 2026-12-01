"""Structured logging utility for RESQ-AI."""

from __future__ import annotations

import logging
import os
from pathlib import Path

from config.settings import BASE_DIR


def get_logger(name: str = "resq_ai") -> logging.Logger:
    """Return a configured logger with console and optional file output."""
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger

    level_name = os.getenv("RESQ_LOG_LEVEL", "INFO").upper()
    level = getattr(logging, level_name, logging.INFO)
    logger.setLevel(level)

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    try:
        log_dir = BASE_DIR / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_dir / "resq_ai.log", encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    except OSError:
        # Fallback silently to console-only logging if filesystem is read-only
        pass

    logger.propagate = False
    return logger
