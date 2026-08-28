# app/core/logging.py
# Logging middleware

import logging
import sys


def setup_logging(level: int = logging.INFO) -> None:
    """Configures root logging format"""
    log_format = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
    logging.basicConfig(
        level=level,
        format=log_format,
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout)],
        force=True,
    )


def get_logger(name: str) -> logging.Logger:
    """Returns a named logger instance for use inside modules"""
    return logging.getLogger(name)
