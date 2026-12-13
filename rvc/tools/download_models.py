"""Download the base models (ContentVec/HuBERT and RMVPE) into ./assets."""

import os
import sys

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT_DIR)

from rvc.lib.download import download_if_missing  # noqa: E402
from rvc.lib.logger import get_logger  # noqa: E402

logger = get_logger(__name__)

ASSETS_DIR = os.path.join(ROOT_DIR, "assets")
FILES = {
    "rmvpe/rmvpe.pt": "https://huggingface.co/Rejekts/project/resolve/main/rmvpe.pt",
    "hubert/hubert_base.pt": "https://huggingface.co/Rejekts/project/resolve/main/hubert_base.pt",
}


def main():
    for relative, url in FILES.items():
        dest = os.path.join(ASSETS_DIR, relative)
        try:
            if not download_if_missing(url, dest):
                logger.info("Already present: %s", relative)
        except Exception as error:
            logger.error("Could not download %s: %s", relative, error)


if __name__ == "__main__":
    main()
