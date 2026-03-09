"""
Structured logging setup with daily rotation.
Call setup_logging() once at application startup.
"""
from __future__ import annotations

import logging
import logging.handlers
from pathlib import Path

from config.settings import settings

LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)-25s | %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def setup_logging(name: str = "trading_bot") -> logging.Logger:
    """
    Configure root logger with:
    - Console handler (stdout, coloured via rich if available)
    - Rotating file handler (daily rotation, 30-day retention)
    """
    level = getattr(logging, settings.log_level.upper(), logging.INFO)
    log_file = settings.logs_dir / f"{name}.log"

    handlers: list[logging.Handler] = []

    # Console handler
    try:
        from rich.logging import RichHandler
        console_handler = RichHandler(
            rich_tracebacks=True,
            markup=True,
            show_time=True,
            show_path=False,
        )
        console_handler.setFormatter(logging.Formatter("%(message)s"))
    except ImportError:
        console_handler = logging.StreamHandler()
        console_handler.setFormatter(logging.Formatter(LOG_FORMAT, DATE_FORMAT))
    console_handler.setLevel(level)
    handlers.append(console_handler)

    # Rotating file handler (daily, keep 30 days)
    settings.logs_dir.mkdir(parents=True, exist_ok=True)
    file_handler = logging.handlers.TimedRotatingFileHandler(
        filename=log_file,
        when="midnight",
        interval=1,
        backupCount=30,
        utc=True,
        encoding="utf-8",
    )
    file_handler.setFormatter(logging.Formatter(LOG_FORMAT, DATE_FORMAT))
    file_handler.setLevel(level)
    handlers.append(file_handler)

    logging.basicConfig(level=level, handlers=handlers, force=True)
    logger = logging.getLogger(name)
    logger.info(f"Logging initialised — level={settings.log_level}, file={log_file}")
    return logger
