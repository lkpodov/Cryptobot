from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional


def setup_logging(
    level: str = "INFO",
    quiet: bool = False,
    log_file: Optional[Path] = None,
) -> logging.Logger:
    logger = logging.getLogger("cryptobot")
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))

    # Reset handlers (avoid duplicates in repeated CLI calls)
    for h in list(logger.handlers):
        logger.removeHandler(h)

    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")

    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    sh.setLevel(logging.WARNING if quiet else getattr(logging, level.upper(), logging.INFO))
    logger.addHandler(sh)

    if log_file is not None:
        attach_file_handler(logger, log_file, level=level)

    logger.propagate = False
    return logger


def attach_file_handler(logger: logging.Logger, log_file: Path, level: str = "INFO") -> None:
    log_file = Path(log_file)
    log_file.parent.mkdir(parents=True, exist_ok=True)
    abs_target = str(log_file.resolve())

    for h in logger.handlers:
        if isinstance(h, logging.FileHandler):
            try:
                if str(Path(h.baseFilename).resolve()) == abs_target:
                    return
            except Exception:
                pass

    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    fh = logging.FileHandler(str(log_file), encoding="utf-8")
    fh.setFormatter(fmt)
    fh.setLevel(getattr(logging, level.upper(), logging.INFO))
    logger.addHandler(fh)
