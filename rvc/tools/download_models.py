"""Download the base models into ./assets.

Downloads:
    - ContentVec feature extractor and RMVPE pitch model
    - The original RVC v2 pretrained generators and discriminators (assets/pretrained_v2)

Every file is checked against the SHA-256 in .env when one is listed there.
Models come from the Asukaa02/VC-bucket Hugging Face bucket first. Each model
has several sources: they are tried in order and the first download
whose checksum matches is kept. A download that does not match (a different
build of the file, a web page or a Git LFS pointer instead of the model, or a
cut-off transfer) is removed and the next source is tried, so a broken file is
never used silently.

Environment:
    RVC_PRETRAINED_BASE_URL   override the pretrained v2 source (for mirrors)
    RVC_PRETRAINED_V2_BASE    alias of the above
    RVC_SKIP_CHECKSUM=1       accept downloads without verifying them (only if
                              you trust the source and the hash in .env is outdated)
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

# Our own storage bucket is the main source (the official RVC repository is
# deliberately not used: it rate-limits and bans Colab). The older mirror stays
# as a fallback.
BUCKET = "https://huggingface.co/buckets/Asukaa02/VC-bucket/resolve"
MIRROR = "https://huggingface.co/Rejekts/project/resolve/main"

# (relative path in assets, download urls in order of preference, checksum key in .env)
BASE_MODELS = [
    (
        "rmvpe/rmvpe.pt",
        [BUCKET + "/rmvpe.pt?download=true", MIRROR + "/rmvpe.pt"],
        "sha256_rmvpe_pt",
    ),
    (
        "contentvec/contentvec_base.pt",
        # Hosted under its original name; it is saved locally as contentvec_base.pt.
        [BUCKET + "/hubert_base.pt?download=true", MIRROR + "/hubert_base.pt"],
        "sha256_contentvec_base_pt",
    ),
]

_pretrained_override = os.environ.get("RVC_PRETRAINED_BASE_URL") or os.environ.get("RVC_PRETRAINED_V2_BASE")
PRETRAINED_V2_BASES = [_pretrained_override.rstrip("/")] if _pretrained_override else []
PRETRAINED_V2_BASES += [
    BUCKET + "/pretrained_v2",
    "https://huggingface.co/buckets/R-Kentaren/Ultimate-RVC-Models/resolve/pretrained_v2",
]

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


def _looks_like_a_web_page(path):
    """True when a small download is an error page or a Git LFS pointer, not a model."""
    if os.path.getsize(path) > 1024 * 1024:
        return False
    with open(path, "rb") as f:
        head = f.read(64).lstrip().lower()
    return head.startswith((b"<", b"version https://git-lfs", b"{"))


def fetch_verified(urls, dest, env_key=None, desc=None):
    """Download dest from the first source whose checksum matches.

    urls may be one url or a list. Returns True if the file is present and valid
    after the call.
    """
    urls = [urls] if isinstance(urls, str) else list(urls)
    skip = os.environ.get("RVC_SKIP_CHECKSUM", "").strip() not in ("", "0")
    expected = None if skip else (expected_sha256(env_key) if env_key else None)
    label = desc or os.path.relpath(dest, ASSETS_DIR)

    if os.path.exists(dest):
        if expected is None or sha256_of(dest) == expected:
            logger.info("Already present: %s", label)
            return True
        logger.warning("Checksum mismatch for the existing %s, downloading again", label)
        os.remove(dest)

    problems = []
    for url in urls:
        host = url.split("/")[2] + "/" + "/".join(url.split("/")[3:5])
        try:
            download_file(url, dest, desc=label)
        except Exception as error:
            logger.warning("Could not download %s from %s: %s", label, host, error)
            problems.append("%s: download failed (%s)" % (host, error))
            continue

        if expected is None:
            if skip:
                logger.warning("Checksum skipped for %s (RVC_SKIP_CHECKSUM is set)", label)
            return True
        actual = sha256_of(dest)
        if actual == expected:
            logger.info("Checksum OK: %s (from %s)", label, host)
            return True

        reason = "got a web page or Git LFS pointer instead of the model" if _looks_like_a_web_page(dest) \
            else "a different or incomplete file (%d bytes)" % os.path.getsize(dest)
        logger.warning("Checksum mismatch for %s from %s: %s", label, host, reason)
        logger.warning("  expected %s", expected)
        logger.warning("  got      %s", actual)
        problems.append("%s: %s" % (host, reason))
        os.remove(dest)

    logger.error("Could not get a valid %s from any source:", label)
    for line in problems:
        logger.error("  - %s", line)
    return False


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
    logger.info("Source for pretrained v2 models: %s", PRETRAINED_V2_BASES[0])

    migrate_legacy_contentvec()
    results = []

    for relative, urls, env_key in BASE_MODELS:
        dest = os.path.join(ASSETS_DIR, relative)
        results.append((relative, fetch_verified(urls, dest, env_key)))

    for name in PRETRAINED_V2_FILES:
        env_key = "sha256_v2_" + name.replace(".", "_")
        dest = os.path.join(ASSETS_DIR, "pretrained_v2", name)
        urls = [f"{base}/{name}?download=true" for base in PRETRAINED_V2_BASES]
        results.append((f"pretrained_v2/{name}", fetch_verified(urls, dest, env_key)))

    failed = [name for name, ok in results if not ok]
    if failed:
        logger.error("%d file(s) are missing or invalid: %s", len(failed), ", ".join(failed))
        logger.error("Run it again later. If a checksum keeps failing and you trust the source, "
                     "set RVC_SKIP_CHECKSUM=1 to accept the download as it is.")
        return 1
    logger.info("All %d models are ready.", len(results))
    return 0


if __name__ == "__main__":
    sys.exit(main())
