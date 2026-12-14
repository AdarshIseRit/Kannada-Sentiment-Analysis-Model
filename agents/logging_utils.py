"""
Logging for the agents.

Replaces the hand-rolled ``print("[AgentName] ...")`` calls: one named logger,
real levels, and a ``LOG_LEVEL`` environment variable. ``train.py`` and
``predict.py`` call :func:`configure_logging` so the console output stays as
friendly as before, while the library code never writes to stdout directly
(which used to interleave with Streamlit's UI logs).
"""

from __future__ import annotations

import logging
import os

LOGGER_NAME = "bhava"
_FORMAT = "%(message)s"

log = logging.getLogger(LOGGER_NAME)


def configure_logging(level: str | None = None) -> logging.Logger:
    """Attach one stream handler to the project logger and set its level."""
    resolved = (level or os.getenv("LOG_LEVEL", "INFO")).upper()
    if not log.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter(_FORMAT))
        log.addHandler(handler)
    log.setLevel(getattr(logging, resolved, logging.INFO))
    log.propagate = False
    return log
