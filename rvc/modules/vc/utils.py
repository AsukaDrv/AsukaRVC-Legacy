import os

from rvc.lib.contentvec import DEFAULT_CONTENTVEC_PATH, load_contentvec


def get_index_path_from_model(sid):
    index_root = os.getenv("index_root", "logs")
    return next(
        (
            path
            for path in [
                os.path.join(root, name)
                for root, _, files in os.walk(index_root, topdown=False)
                for name in files
                if name.endswith(".index") and "trained" not in name
            ]
            if sid.split(".")[0] in path
        ),
        "",
    )


def load_hubert(config, model_path=DEFAULT_CONTENTVEC_PATH):
    """Load the ContentVec (HuBERT-base) feature extractor used by RVC."""
    return load_contentvec(model_path, config.device, config.is_half)
