import os

from rvc.lib.contentvec import DEFAULT_CONTENTVEC_PATH, load_contentvec


def get_index_path_from_model(sid):
    """Return the finished index file that belongs to the model `sid`, or "" if there is none.

    New indexes are saved next to the model weights. The folders from index_root (default
    "logs") are searched too, so indexes built by older versions are still found.
    """
    model_name = sid.split(".")[0]
    folders = [
        os.getenv("weight_root", "assets/weights"),
        os.getenv("index_root", "logs"),
        os.getenv("outside_index_root", "assets/indices"),
    ]
    for folder in dict.fromkeys(folders):  # keeps the order, drops duplicates
        if not folder or not os.path.isdir(folder):
            continue
        for root, _, files in os.walk(folder, topdown=False):
            for name in sorted(files):
                path = os.path.join(root, name)
                if name.endswith(".index") and "trained" not in name and model_name in path:
                    return path
    return ""


def load_hubert(config, model_path=DEFAULT_CONTENTVEC_PATH):
    """Load the ContentVec (HuBERT-base) feature extractor used by RVC."""
    return load_contentvec(model_path, config.device, config.is_half)
