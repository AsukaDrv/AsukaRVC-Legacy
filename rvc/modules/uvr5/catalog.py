"""Model catalog for vocal separation.

Uses the same model list as audio-separator (the UVR model list with SDR
scores). The list is cached in the model folder, so the UI still works offline
with the last known list.
"""

import json
import os
import re
import time

from rvc.lib.logger import get_logger

logger = get_logger(__name__)

DEFAULT_UVR5_DIR = os.path.join("assets", "uvr5_weights")
CACHE_FILE = "model_catalog.json"
CACHE_MAX_AGE_SECONDS = 24 * 60 * 60
DEFAULT_MODEL = "UVR-MDX-NET-Inst_HQ_3.onnx"


def model_dir():
    return os.getenv("weight_uvr5_root", DEFAULT_UVR5_DIR)


def _separator(directory):
    from audio_separator.separator import Separator

    return Separator(model_file_dir=directory, log_level=40)  # 40 = ERROR


def _basename(path):
    return os.path.basename(str(path).split("?")[0])


def flatten(grouped, directory):
    """Turn audio-separator's {type: {name: info}} structure into a flat list of dicts."""
    entries = []
    for model_type, models in grouped.items():
        for friendly_name, info in models.items():
            filename = info.get("filename")
            if not filename:
                continue
            scores = info.get("scores") or {}
            sdr = {
                stem.lower(): round(float(values["SDR"]), 2)
                for stem, values in scores.items()
                if isinstance(values, dict) and "SDR" in values
            }
            mean = round(sum(sdr.values()) / len(sdr), 2) if sdr else None
            files = info.get("download_files") or [filename]
            installed = all(os.path.exists(os.path.join(directory, _basename(f))) for f in files)
            entries.append(
                {
                    "name": friendly_name,
                    "type": model_type,
                    "filename": filename,
                    "stems": sorted(sdr),
                    "sdr": sdr,
                    "mean_sdr": mean,
                    "installed": installed,
                }
            )
    entries.sort(key=lambda e: (e["mean_sdr"] is None, -(e["mean_sdr"] or 0), e["name"]))
    return entries


def _cache_path(directory):
    return os.path.join(directory, CACHE_FILE)


def _read_cache(directory):
    path = _cache_path(directory)
    if not os.path.exists(path):
        return None, None
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data.get("entries", []), data.get("fetched_at")


def fetch_catalog(directory=None, refresh=False):
    """Return the model entries. Uses the cache unless it is missing, stale or refresh=True."""
    directory = directory or model_dir()
    os.makedirs(directory, exist_ok=True)

    cached, fetched_at = _read_cache(directory)
    fresh = cached is not None and fetched_at and time.time() - fetched_at < CACHE_MAX_AGE_SECONDS
    if cached is not None and fresh and not refresh:
        return _with_installed(cached, directory)

    try:
        grouped = _separator(directory).list_supported_model_files()
        entries = flatten(grouped, directory)
    except Exception as error:
        logger.warning("Could not fetch the model list: %s", error)
        if cached is not None:
            logger.info("Using the cached model list (%d models)", len(cached))
            return _with_installed(cached, directory)
        return []

    with open(_cache_path(directory), "w", encoding="utf-8") as f:
        json.dump({"fetched_at": time.time(), "entries": entries}, f, ensure_ascii=False, indent=1)
    logger.info("Model list updated: %d models", len(entries))
    return entries


def _with_installed(entries, directory):
    for entry in entries:
        entry["installed"] = os.path.exists(os.path.join(directory, entry["filename"]))
    return entries


def local_model_files(directory=None):
    directory = directory or model_dir()
    if not os.path.isdir(directory):
        return []
    return sorted(
        name
        for name in os.listdir(directory)
        if name.lower().endswith((".pth", ".onnx", ".ckpt", ".th"))
    )


def normalize_model_name(value):
    """Return a plain file name from whatever the UI sends.

    Accepts a plain name, a (label, value) pair, or a label string such as
    "name.onnx  ·  MDX  ·  SDR 10.1" from older dropdowns.
    """
    if isinstance(value, (list, tuple)):
        value = value[-1] if value else ""
    text = str(value or "").strip()
    if text.startswith("(") and text.endswith(")") and "'" in text:
        # a stringified pair, e.g. "('label', 'name.onnx')"
        parts = re.findall(r"'([^']*)'", text)
        if parts:
            text = parts[-1].strip()
    if "  ·  " in text:
        text = text.split("  ·  ")[0].strip()
    return text


def model_choices(entries, directory=None):
    """Plain file names for the dropdown: catalog models (best SDR first), then local-only files."""
    names = [entry["filename"] for entry in entries]
    catalog_names = set(names)
    names += [name for name in local_model_files(directory) if name not in catalog_names]
    return names


def describe_model(value, entries, directory=None):
    """Markdown details for the selected model, shown under the dropdown."""
    directory = directory or model_dir()
    name = normalize_model_name(value)
    if not name:
        return "Pick a model from the list, or type a model file name."

    entry = next((e for e in entries if e["filename"] == name), None)
    if entry is None:
        if os.path.exists(os.path.join(directory, name)):
            return f"**{name}**  \nLocal model file. It is not in the audio-separator list, so it has no SDR score."
        return (
            f"**{name}**  \nNot in the audio-separator list and not in the model folder. "
            "Check the file name, or pick a model from the list."
        )

    score = f"{entry['mean_sdr']}" if entry["mean_sdr"] is not None else "no score"
    stems = ", ".join(f"{stem} {value}" for stem, value in entry["sdr"].items()) or "no per-stem scores"
    status = (
        "Installed."
        if entry["installed"]
        else "Not downloaded yet. It downloads automatically when you separate, or use **Download model**."
    )
    return (
        f"**{entry['name']}**  \n`{entry['filename']}`  \n"
        f"Type: {entry['type']} · Mean SDR: {score} · {stems}  \n{status}"
    )


def default_model(entries, directory=None):
    filenames = [e["filename"] for e in entries]
    if DEFAULT_MODEL in filenames:
        return DEFAULT_MODEL
    installed = [e["filename"] for e in entries if e["installed"]]
    if installed:
        return installed[0]
    if filenames:
        return filenames[0]
    local = local_model_files(directory)
    return local[0] if local else None


def download_model(filename, directory=None):
    """Download one model with audio-separator's own downloader. Returns a status message."""
    directory = directory or model_dir()
    filename = normalize_model_name(filename)
    if not filename:
        return "Please select a model first."
    separator = _separator(directory)
    try:
        separator.download_model_files(filename)
    except ValueError as error:  # name is not in the model list
        logger.warning("%s", error)
        return f"Could not download {filename}: it is not in the model list."
    except Exception as error:
        logger.exception("Download failed for %s", filename)
        return f"Could not download {filename}: {error}"
    if os.path.exists(os.path.join(directory, filename)):
        return f"{filename} is ready."
    return f"{filename} was not found in the model list."


def leaderboard_rows(entries, model_type=None, search=None):
    """Rows for the leaderboard table: rank, model, type, per-stem SDR, mean, status."""
    rows = []
    needle = (search or "").strip().lower()
    for entry in entries:
        if model_type and model_type != "All" and entry["type"] != model_type:
            continue
        haystack = f"{entry['name']} {entry['filename']}".lower()
        if needle and needle not in haystack:
            continue
        rows.append(
            [
                entry["filename"],
                entry["name"],
                entry["type"],
                entry["sdr"].get("vocals", ""),
                entry["sdr"].get("instrumental", ""),
                entry["mean_sdr"] if entry["mean_sdr"] is not None else "",
                ", ".join(entry["stems"]),
                "yes" if entry["installed"] else "no",
            ]
        )
    for rank, row in enumerate(rows, start=1):
        row.insert(0, rank)
    return rows


LEADERBOARD_HEADERS = ["Rank", "File", "Model", "Type", "Vocals SDR", "Instrumental SDR", "Mean SDR", "Stems", "Installed"]
