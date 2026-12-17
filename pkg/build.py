"""Build the preinstalled runtime in pkg/python (maintainers only).

Run this once on the target OS. End users
receive the finished folder and never install anything.

Usage: uv run --no-project pkg/build.py [--torch cu126|cpu|auto]
"""

import argparse
import os
import shutil
import subprocess
from pathlib import Path

PYTHON_VERSION = "3.13"
PKG_DIR = Path(__file__).resolve().parent
ROOT_DIR = PKG_DIR.parent
RUNTIME_DIR = PKG_DIR / "python"
STAGING_DIR = PKG_DIR / ".staging"


def run(*command):
    subprocess.run([str(part) for part in command], check=True, cwd=ROOT_DIR)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--torch", default="cu126", help="PyTorch backend")
    args = parser.parse_args()

    for folder in (RUNTIME_DIR, STAGING_DIR):
        shutil.rmtree(folder, ignore_errors=True)

    # A standalone CPython is relocatable, unlike a virtual environment.
    run("uv", "python", "install", PYTHON_VERSION,
        "--install-dir", STAGING_DIR, "--no-bin")
    source = next(
        path for path in STAGING_DIR.glob("cpython-*")
        if path.is_dir() and not path.is_symlink()
    )
    shutil.move(source, RUNTIME_DIR)
    shutil.rmtree(STAGING_DIR)

    python = RUNTIME_DIR / ("python.exe" if os.name == "nt" else "bin/python3")
    run("uv", "pip", "install", "--python", python, "--break-system-packages",
        "--link-mode", "copy", "--torch-backend", args.torch,
        "-r", ROOT_DIR / "requirements.txt")

    run(python, "-c", "import torch, gradio, librosa, faiss; print('Runtime OK')")


if __name__ == "__main__":
    main()
