"""Consistent logging for scripts and library code.

Library modules should just use ``logging.getLogger(__name__)``. Entry-point
scripts call :func:`get_logger` once (optionally with a log file inside the run
directory) so every message has the same format.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def get_logger(
    name: str = "neurogen",
    level: str | int = "INFO",
    log_file: str | Path | None = None,
) -> logging.Logger:
    """Configure and return a logger.

    Handlers are attached to the top-level ``neurogen`` logger, so messages from
    every ``neurogen.*`` module share the format and file. Calling this more than
    once does not duplicate handlers.

    Args:
        name: Logger name to return (e.g. ``"neurogen.gan.train"``).
        level: Logging level name or number.
        log_file: Optional file that also receives all messages.
    """
    root = logging.getLogger("neurogen")
    root.setLevel(level)
    root.propagate = False
    formatter = logging.Formatter(LOG_FORMAT, DATE_FORMAT)

    if not any(getattr(h, "_neurogen_console", False) for h in root.handlers):
        console = logging.StreamHandler(sys.stdout)
        console.setFormatter(formatter)
        console._neurogen_console = True  # type: ignore[attr-defined]
        root.addHandler(console)

    if log_file is not None:
        log_path = Path(log_file).resolve()
        already = any(
            isinstance(h, logging.FileHandler) and Path(h.baseFilename) == log_path for h in root.handlers
        )
        if not already:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            fh = logging.FileHandler(log_path, encoding="utf-8")
            fh.setFormatter(formatter)
            root.addHandler(fh)

    logger = logging.getLogger(name)
    logger.setLevel(level)
    return logger
