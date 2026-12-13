"""Streaming downloads with a single-line progress bar.

The bar is redrawn in place on one terminal line. Data is written to a
``.part`` file first and renamed only when complete, so an interrupted
download never looks like a finished file.
"""

import io
import os
import sys

import requests

from rvc.lib.logger import get_logger

try:
    from tqdm import tqdm
except ImportError:
    tqdm = None

logger = get_logger(__name__)

DEFAULT_TIMEOUT = (10, 60)  # (connect, read) seconds
CHUNK_SIZE = 1 << 16


def _stream(url, timeout, desc, out, quiet=False):
    """Stream url into the writable object out, drawing a single-line bar."""
    with requests.get(url, stream=True, timeout=timeout, allow_redirects=True) as response:
        response.raise_for_status()
        total = int(response.headers.get("content-length", 0)) or None

        if tqdm is None or quiet:
            for chunk in response.iter_content(CHUNK_SIZE):
                out.write(chunk)
            return

        with tqdm(
            total=total,
            desc=desc,
            unit="B",
            unit_scale=True,
            unit_divisor=1024,
            dynamic_ncols=True,
            leave=True,
            file=sys.stdout,
            mininterval=0.2,
        ) as bar:
            for chunk in response.iter_content(CHUNK_SIZE):
                out.write(chunk)
                bar.update(len(chunk))


def download_file(url, dest, desc=None, timeout=DEFAULT_TIMEOUT, quiet=False):
    """Download url to dest. Returns dest. Raises on HTTP or network errors."""
    dest_dir = os.path.dirname(os.path.abspath(dest))
    os.makedirs(dest_dir, exist_ok=True)
    partial = dest + ".part"
    label = desc or os.path.basename(dest)

    logger.info("Downloading %s", label)
    try:
        with open(partial, "wb") as out:
            _stream(url, timeout, label, out, quiet=quiet)
        os.replace(partial, dest)
    except BaseException:
        if os.path.exists(partial):
            os.remove(partial)
        raise
    logger.info("Saved %s", os.path.relpath(dest))
    return dest


def download_bytes(url, desc=None, timeout=DEFAULT_TIMEOUT, quiet=False):
    """Download url into memory with the same progress bar. Returns a BytesIO positioned at 0."""
    label = desc or url.rsplit("/", 1)[-1].split("?")[0] or url
    logger.info("Downloading %s", label)
    buffer = io.BytesIO()
    _stream(url, timeout, label, buffer, quiet=quiet)
    buffer.seek(0)
    return buffer


def download_if_missing(url, dest, desc=None):
    """Download url to dest unless dest already exists. Returns True when a download happened."""
    if os.path.exists(dest):
        return False
    download_file(url, dest, desc=desc)
    return True
