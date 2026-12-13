"""Central logging setup for AsukaRVC.

Environment variables:
    RVC_LOG_LEVEL   DEBUG, INFO (default), WARNING, ERROR
    RVC_LOG_FILE    optional path; every log record is also appended to this file
    NO_COLOR        disable colored console output

Console output goes through tqdm.write, so log lines never break a progress bar.
"""

import logging
import os
import sys

try:
    from tqdm import tqdm
except ImportError:  # tqdm is in requirements.txt, but keep logging usable without it
    tqdm = None

LOG_LEVEL_ENV = "RVC_LOG_LEVEL"
LOG_FILE_ENV = "RVC_LOG_FILE"
CONSOLE_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
FILE_FORMAT = "%(asctime)s | %(levelname)-8s | %(processName)s | %(name)s:%(lineno)d | %(message)s"
DATE_FORMAT = "%H:%M:%S"

# Third-party libraries that are chatty at INFO level.
QUIET_LOGGERS = (
    "numba",
    "matplotlib",
    "urllib3",
    "markdown_it",
    "httpx",
    "httpcore",
    "filelock",
    "PIL",
    "multipart",
    "asyncio",
    "faiss",
)

_configured = False


class TqdmLoggingHandler(logging.StreamHandler):
    """Console handler that prints through tqdm.write so logs never break a progress bar."""

    def emit(self, record):
        try:
            msg = self.format(record)
            if tqdm is not None:
                tqdm.write(msg, file=self.stream or sys.stdout)
            else:
                (self.stream or sys.stdout).write(msg + "\n")
            self.flush()
        except Exception:
            self.handleError(record)


class ColorFormatter(logging.Formatter):
    COLORS = {
        logging.DEBUG: "\033[90m",
        logging.INFO: "\033[0m",
        logging.WARNING: "\033[33m",
        logging.ERROR: "\033[31m",
        logging.CRITICAL: "\033[1;31m",
    }
    RESET = "\033[0m"

    def __init__(self, fmt=CONSOLE_FORMAT, datefmt=DATE_FORMAT, use_color=True):
        super().__init__(fmt, datefmt)
        self.use_color = use_color

    def format(self, record):
        msg = super().format(record)
        if self.use_color:
            return f"{self.COLORS.get(record.levelno, '')}{msg}{self.RESET}"
        return msg


def level_from_env(default=logging.INFO):
    name = os.environ.get(LOG_LEVEL_ENV, "").strip().upper()
    level = getattr(logging, name, None) if name else None
    return level if isinstance(level, int) else default


def setup_logging(level=None, log_file=None):
    """Configure the root logger once. Safe to call from every entry point."""
    global _configured
    root = logging.getLogger()
    if _configured:
        return root

    root.setLevel(level if level is not None else level_from_env())

    use_color = sys.stdout.isatty() and "NO_COLOR" not in os.environ
    console = TqdmLoggingHandler(sys.stdout)
    console.setFormatter(ColorFormatter(CONSOLE_FORMAT, DATE_FORMAT, use_color=use_color))
    root.addHandler(console)

    log_file = log_file or os.environ.get(LOG_FILE_ENV)
    if log_file:
        os.makedirs(os.path.dirname(os.path.abspath(log_file)), exist_ok=True)
        file_handler = logging.FileHandler(log_file, mode="a", encoding="utf-8")
        file_handler.setFormatter(logging.Formatter(FILE_FORMAT, DATE_FORMAT))
        root.addHandler(file_handler)

    for name in QUIET_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)

    _configured = True
    return root


def get_logger(name):
    setup_logging()
    return logging.getLogger(name)
