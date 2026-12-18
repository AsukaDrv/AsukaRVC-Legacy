"""Download the base models into ./assets.

Downloads:
    - ContentVec feature extractor and RMVPE pitch model
    - The original RVC v2 pretrained generators and discriminators (assets/pretrained_v2)

Every file is checked against the SHA-256 in .env when one is listed there.
A file that does not match is removed and reported, so a broken download is
never used silently.

Environment:
    RVC_PRETRAINED_BASE_URL   override the pretrained v2 source (for mirrors)
    RVC_PRETRAINED_V2_BASE    alias of the above
"""

import hashlib
import os
import sys

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT_DIR)

from dotenv import load_dotenv  # noqa: E402

from rvc.lib.download import download_file  # noqa: E402
from rvc.lib.logger import get_logger  # noqa: E402

logger = get_logger(__name__)

ASSETS_DIR = os.path.join(ROOT_DIR, "assets")

# (relative path in assets, download url, checksum key in .env)
BASE_MODELS = [
    (
        "rmvpe/rmvpe.pt",
        "https://huggingface.co/Rejekts/project/resolve/main/rmvpe.pt",
        "sha256_rmvpe_pt",
    ),
    (
        "contentvec/contentvec_base.pt",
        # The file is hosted under its original name; it is saved locally as contentvec_base.pt.
        "https://huggingface.co/Rejekts/project/resolve/main/hubert_base.pt",
        "sha256_contentvec_base_pt",
    ),
]

PRETRAINED_V2_BASE = os.environ.get(
    "RVC_PRETRAINED_BASE_URL",
    os.environ.get(
        "RVC_PRETRAINED_V2_BASE",
        "https://huggingface.co/buckets/R-Kentaren/Ultimate-RVC-Models/resolve/pretrained_v2",
    ),
).rstrip("/")

PRETRAINED_V2_FILES = [
    "D32k.pth", "D40k.pth", "D48k.pth",
    "G32k.pth", "G40k.pth", "G48k.pth",
    "f0D32k.pth", "f0D40k.pth", "f0D48k.pth",
    "f0G32k.pth", "f0G40k.pth", "f0G48k.pth",
]


def expected_sha256(env_key):
    """Read the expected hash from the environment (.env is loaded in main())."""
    value = os.environ.get(env_key, "").strip()
    return value or None


def sha256_of(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch_verified(url, dest, env_key=None, desc=None):
    """Download url to dest unless a file with the expected hash already exists.

    Returns True if the file is present and valid after the call.
    """
    expected = expected_sha256(env_key) if env_key else None
    label = desc or os.path.relpath(dest, ASSETS_DIR)

    if os.path.exists(dest):
        if expected is None or sha256_of(dest) == expected:
            logger.info("Already present: %s", label)
            return True
        logger.warning("Checksum mismatch for %s, downloading again", label)
        os.remove(dest)

    try:
        download_file(url, dest, desc=label)
    except Exception as error:
        logger.error("Could not download %s: %s", label, error)
        return False

    if expected is not None:
        actual = sha256_of(dest)
        if actual != expected:
            logger.error("Checksum mismatch after download: %s (got %s)", label, actual[:12])
            os.remove(dest)
            return False
        logger.info("Checksum OK: %s", label)
    return True


def migrate_legacy_contentvec():
    """Move assets/hubert/hubert_base.pt to assets/contentvec/contentvec_base.pt (same file)."""
    old = os.path.join(ASSETS_DIR, "hubert", "hubert_base.pt")
    new = os.path.join(ASSETS_DIR, "contentvec", "contentvec_base.pt")
    if os.path.isfile(old) and not os.path.exists(new):
        os.makedirs(os.path.dirname(new), exist_ok=True)
        os.replace(old, new)
        logger.info("Moved the existing ContentVec checkpoint to assets/contentvec/")


def main():
    load_dotenv(os.path.join(ROOT_DIR, ".env"))
    logger.info("Source for pretrained v2 models: %s", PRETRAINED_V2_BASE)

    migrate_legacy_contentvec()
    results = []

    for relative, url, env_key in BASE_MODELS:
        dest = os.path.join(ASSETS_DIR, relative)
        results.append((relative, fetch_verified(url, dest, env_key)))

    for name in PRETRAINED_V2_FILES:
        env_key = "sha256_v2_" + name.replace(".", "_")
        dest = os.path.join(ASSETS_DIR, "pretrained_v2", name)
        url = f"{PRETRAINED_V2_BASE}/{name}?download=true"
        results.append((f"pretrained_v2/{name}", fetch_verified(url, dest, env_key)))

    failed = [name for name, ok in results if not ok]
    if failed:
        logger.error("%d file(s) are missing or invalid: %s", len(failed), ", ".join(failed))
        return 1
    logger.info("All %d models are ready.", len(results))
    return 0


if __name__ == "__main__":
    sys.exit(main())
