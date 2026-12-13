"""Vocal / instrumental separation (UVR5) powered by the audio-separator package."""

import logging
import os

logger = logging.getLogger(__name__)

SUPPORTED_AUDIO_EXTENSIONS = (".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac")
SUPPORTED_MODEL_EXTENSIONS = (".pth", ".onnx", ".ckpt")
DEFAULT_UVR5_DIR = os.path.join("assets", "uvr5_weights")


def list_uvr5_models(model_dir=None):
    """Return the model file names available in the UVR5 weight folder."""
    model_dir = model_dir or os.getenv("weight_uvr5_root", DEFAULT_UVR5_DIR)
    if not os.path.isdir(model_dir):
        return []
    return sorted(
        name
        for name in os.listdir(model_dir)
        if name.lower().endswith(SUPPORTED_MODEL_EXTENSIONS)
    )


def _collect_inputs(inp_root, paths):
    files = []
    if inp_root and os.path.isdir(inp_root):
        for name in sorted(os.listdir(inp_root)):
            if name.lower().endswith(SUPPORTED_AUDIO_EXTENSIONS):
                files.append(os.path.join(inp_root, name))
    for path in paths or []:
        path = str(path).strip().strip('"')
        if path and path.lower().endswith(SUPPORTED_AUDIO_EXTENSIONS):
            files.append(path)
    return files


def uvr(model_name, inp_root, save_root_vocal, paths, save_root_ins, agg, format0):
    """
    Separate every input track into vocals and instrumentals.

    model_name       file name inside assets/uvr5_weights
    inp_root         folder with input audio (may be empty)
    paths            extra individual file paths (may be empty)
    save_root_vocal  output folder for vocals
    save_root_ins    output folder for instrumentals
    agg              aggressiveness (0-20), used by VR-architecture models
    format0          output container: wav, flac, mp3 or m4a
    Returns a human-readable status message.
    """
    from audio_separator.separator import Separator

    from rvc.modules.uvr5.catalog import normalize_model_name

    model_name = normalize_model_name(model_name)
    model_dir = os.getenv("weight_uvr5_root", DEFAULT_UVR5_DIR)
    os.makedirs(model_dir, exist_ok=True)
    if not model_name:
        return "Please select a separation model."
    inputs = _collect_inputs(inp_root, paths)
    if not inputs:
        return "No audio files found. Put tracks in the input folder or upload them."

    os.makedirs(save_root_vocal, exist_ok=True)
    os.makedirs(save_root_ins, exist_ok=True)
    output_format = format0 if format0 in ("wav", "flac", "mp3", "m4a") else "wav"

    separator = Separator(
        model_file_dir=model_dir,
        output_dir=save_root_vocal,
        output_format=output_format.upper(),
        vr_params={"aggression": int(agg)},
    )
    try:
        separator.load_model(model_filename=model_name)
    except Exception as error:
        logger.exception("Could not load separation model %s", model_name)
        return f"Could not load model {model_name}: {error}. Pick a model from the list or download it first."

    done, failed = 0, []
    for audio_path in inputs:
        try:
            outputs = separator.separate(audio_path)
            for out in outputs:
                out_path = out if os.path.isabs(out) else os.path.join(save_root_vocal, out)
                target = save_root_vocal if "vocal" in os.path.basename(out_path).lower() else save_root_ins
                os.replace(out_path, os.path.join(target, os.path.basename(out_path)))
            done += 1
            logger.info("Separated %s", audio_path)
        except Exception as error:  # keep going on a bad file
            logger.exception("Failed to separate %s", audio_path)
            failed.append(f"{os.path.basename(audio_path)}: {error}")

    message = f"Finished {done}/{len(inputs)} file(s). Vocals -> {save_root_vocal}, instrumentals -> {save_root_ins}"
    if failed:
        message += "\nFailed:\n" + "\n".join(failed)
    return message
