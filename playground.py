"""AsukaRVC PlayGround: a small Gradio UI for quick voice conversion.

Run it from anywhere:
    python playground.py

Set the UI language with the RVC_LANG environment variable, for example:
    RVC_LANG=id_ID python playground.py
"""

import glob
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from datetime import datetime

import numpy as np
import torch
from scipy.io import wavfile

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT_DIR)
sys.path.insert(0, ROOT_DIR)

# The RVC core reads these paths from the environment, so set them before importing it.
os.environ["rmvpe_root"] = os.path.join("assets", "rmvpe")
os.environ["index_root"] = "logs"
os.environ["weight_root"] = os.path.join("assets", "weights")

import gradio as gr  # noqa: E402

from rvc.configs.config import Config  # noqa: E402
from rvc.lib.download import download_file  # noqa: E402
from rvc.lib.logger import get_logger, setup_logging  # noqa: E402
from rvc.i18n.i18n import I18nAuto  # noqa: E402
from rvc.modules.vc.modules import VC  # noqa: E402

setup_logging()
logger = get_logger("playground")

i18n = I18nAuto()

ASSETS_DIR = os.path.join(ROOT_DIR, "assets")
WEIGHTS_DIR = os.path.join(ASSETS_DIR, "weights")
LOGS_DIR = os.path.join(ROOT_DIR, "logs")
AUDIO_DIR = os.path.join(ROOT_DIR, "audios")
INFER_CLI = os.path.join(ROOT_DIR, "rvc", "tools", "cmd", "infer_cli.py")
AUDIO_EXTENSIONS = (".wav", ".mp3", ".ogg", ".flac", ".aac")
MODEL_EXTENSIONS = (".pth", ".index", ".zip")

# Conversion settings shared by the single and the batch conversion (not shown in the UI).
FILTER_RADIUS = 3
RESAMPLE_SR = 0
RMS_MIX_RATE = 0.0
PROTECT = 0.0

# Base models downloaded on first start if they are missing.
DEFAULT_ASSETS = {
    "rmvpe/rmvpe.pt": "https://huggingface.co/buckets/Asukaa02/VC-bucket/resolve/rmvpe.pt?download=true",
    "contentvec/contentvec_base.pt": "https://huggingface.co/buckets/Asukaa02/VC-bucket/resolve/hubert_base.pt?download=true",
    "pretrained_v2/D40k.pth": "https://huggingface.co/buckets/Asukaa02/VC-bucket/resolve/pretrained_v2/D40k.pth?download=true",
    "pretrained_v2/G40k.pth": "https://huggingface.co/buckets/Asukaa02/VC-bucket/resolve/pretrained_v2/G40k.pth?download=true",
    "pretrained_v2/f0D40k.pth": "https://huggingface.co/buckets/Asukaa02/VC-bucket/resolve/pretrained_v2/f0D40k.pth?download=true",
    "pretrained_v2/f0G40k.pth": "https://huggingface.co/buckets/Asukaa02/VC-bucket/resolve/pretrained_v2/f0G40k.pth?download=true",
}

vc = None  # created in main()


# ----------------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------------

def log_failure(message, error):
    """Expected failures (network, missing files, bad input) get one clear line.

    The full traceback is kept for debugging at DEBUG level, not printed by default.
    """
    logger.error("%s: %s", message, error)
    logger.debug("Traceback", exc_info=True)


def last_lines(text, count=12):
    lines = [line for line in (text or "").splitlines() if line.strip()]
    return "\n".join(lines[-count:])


def warn(text):
    logger.warning(text)
    try:
        gr.Warning(text)
    except Exception:
        pass


def show_available(folder, suffix=None):
    """List entries in a folder (optionally filtered by suffix). Never empty: returns [""]."""
    if not os.path.isdir(folder):
        return [""]
    names = sorted(n for n in os.listdir(folder) if suffix is None or n.endswith(suffix))
    return names or [""]


def show_audio():
    """Audio files in the audios folder (no sub-folders, no other file types). Never empty."""
    if not os.path.isdir(AUDIO_DIR):
        return [""]
    names = sorted(
        n for n in os.listdir(AUDIO_DIR)
        if n.lower().endswith(AUDIO_EXTENSIONS) and os.path.isfile(os.path.join(AUDIO_DIR, n))
    )
    return names or [""]


def weights_update(value=None):
    update = {"choices": show_available(WEIGHTS_DIR, ".pth"), "__type__": "update"}
    if value is not None:
        update["value"] = value
    return update


def sanitize_model_name(name):
    """Turn a user-supplied name into a safe folder/file stem (Unicode letters are kept)."""
    name = os.path.basename(name.strip())
    for ext in MODEL_EXTENSIONS:
        if name.lower().endswith(ext):
            name = name[: -len(ext)]
            break
    return re.sub(r"[^\w\-.]+", "_", name).strip("._")


def model_name_from_url(url):
    return os.path.basename(url.split("?")[0].rstrip("/"))


def load_model_catalog():
    """Model list from the community spreadsheet. Empty if offline or unavailable."""
    try:
        from rvc.tools.useftools import models

        return models
    except Exception as error:
        logger.warning("Model catalog unavailable: %s", error)
        return {}


# ----------------------------------------------------------------------------
# Downloads
# ----------------------------------------------------------------------------

def ensure_default_assets():
    for relative, url in DEFAULT_ASSETS.items():
        dest = os.path.join(ASSETS_DIR, relative)
        if os.path.exists(dest):
            continue
        try:
            download_file(url, dest, desc=relative)
        except Exception as error:
            logger.error("Could not download %s: %s", relative, error)


def _optional_import(module, message):
    try:
        return __import__(module)
    except ImportError as error:
        raise RuntimeError(i18n(message)) from error


def _download_source(url, model, folder):
    """Download a model source into folder and return the local file path."""
    if "drive.google.com" in url:
        gdown = _optional_import("gdown", "Install gdown to download from Google Drive links.")
        target = os.path.join(folder, f"{model}.zip")
        result = gdown.download(url, target, quiet=False, fuzzy=True)
        if not result or not os.path.exists(target):
            raise RuntimeError("Google Drive did not return the file (check the link and sharing settings)")
        return target

    if "mega.nz" in url:
        _optional_import("mega", "Install mega.py to download from mega.nz links.")
        from mega import Mega

        Mega().download_url(url, folder)
        files = os.listdir(folder)
        if not files:
            raise RuntimeError(i18n("Download failed. Check the console for details."))
        return os.path.join(folder, files[0])

    filename = model_name_from_url(url) or f"{model}.zip"
    target = os.path.join(folder, filename)
    download_file(url, target)
    return target


def _install_single(path, model):
    """Copy a .pth (inference weights) or .index file into the right folder. Returns True if installed."""
    if path.endswith(".index"):
        dest_dir = os.path.join(LOGS_DIR, model)
        os.makedirs(dest_dir, exist_ok=True)
        shutil.copy2(path, os.path.join(dest_dir, os.path.basename(path)))
        return True
    if path.endswith(".pth"):
        os.makedirs(WEIGHTS_DIR, exist_ok=True)
        shutil.copy2(path, os.path.join(WEIGHTS_DIR, f"{model}.pth"))
        return True
    return False


def install_downloaded(path, model):
    """Install a downloaded file. Archives are extracted; training checkpoints (G_/D_) are skipped."""
    if not zipfile.is_zipfile(path):
        return _install_single(path, model)

    installed = False
    with tempfile.TemporaryDirectory() as extract_dir:
        with zipfile.ZipFile(path) as archive:
            archive.extractall(extract_dir)
        for root, _, files in os.walk(extract_dir):
            for name in files:
                if name.endswith(".pth") and ("G_" in name or "D_" in name):
                    continue
                installed |= _install_single(os.path.join(root, name), model)
    return installed


def fetch_model(url, model):
    """Download a model and install it. Returns the status message to show the user."""
    folder = tempfile.mkdtemp(prefix="asuka_dl_")
    try:
        path = _download_source(url, model, folder)
        if install_downloaded(path, model):
            return i18n("Model downloaded successfully.")
        return i18n("No model file was found in the archive.")
    except Exception as error:
        log_failure(f"Model download failed for {url}", error)
        return i18n("Download failed. Check the console for details.")
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def download_from_url(url, model_name):
    url = (url or "").strip()
    if not url:
        return i18n("URL cannot be empty."), weights_update()

    model = sanitize_model_name(model_name or model_name_from_url(url))
    if not model:
        return i18n("Please name your model, for example: My-Model"), weights_update()

    logger.info("Downloading model '%s' from %s", model, url)
    url = url.replace("/blob/main/", "/resolve/main/")
    return fetch_model(url, model), weights_update()


# ----------------------------------------------------------------------------
# Model and audio handling
# ----------------------------------------------------------------------------

def import_from_catalog(catalog, name):
    url = catalog.get(name or "")
    if not url:
        return i18n("Unknown model selected."), weights_update()
    return download_from_url(url, name)


def load_model(model_name, index_name):
    logs = show_available(LOGS_DIR)
    stem = os.path.splitext(model_name or "")[0]
    if stem and stem in logs:
        index_value = stem
    else:
        index_value = index_name
        warn(i18n("Could not find a matching index file."))
    if model_name:
        try:
            vc.get_vc(model_name, 0, 0)
        except Exception as error:
            log_failure(f"Could not load model {model_name}", error)
    return {"choices": logs, "value": index_value, "__type__": "update"}


def find_index_file(index_name):
    """Return the first .index file inside logs/<index_name>, or "" when there is none."""
    if not index_name:
        return ""
    matches = sorted(glob.glob(os.path.join(LOGS_DIR, index_name, "*.index")))
    return matches[0] if matches else ""


def convert(audio_name, model_name, index_name, index_rate, pitch, method):
    no_audio_update = {"choices": show_audio(), "__type__": "update"}

    if not model_name:
        warn(i18n("Please select a voice model first."))
        return no_audio_update, None, i18n("Please select a voice model first.")
    if not audio_name:
        warn(i18n("Please select an audio file first."))
        return no_audio_update, None, i18n("Please select an audio file first.")

    warn(i18n("Your audio is being converted. Please wait."))

    index_path = find_index_file(index_name)
    if not index_path:
        warn(i18n("Could not find a matching index file."))

    output_name = f"cli_output_{datetime.now():%Y%m%d%H%M%S}.wav"
    output_path = os.path.join(AUDIO_DIR, output_name)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    command = [
        sys.executable,  # use the same interpreter (and virtualenv) as this app
        INFER_CLI,
        "--f0up_key", str(int(pitch)),
        "--input_path", os.path.join(AUDIO_DIR, audio_name),
        "--index_path", index_path,
        "--f0method", method,
        "--opt_path", output_path,
        "--model_name", model_name,
        "--index_rate", str(float(index_rate)),
        "--device", device,
        "--filter_radius", str(FILTER_RADIUS),
        "--resample_sr", str(RESAMPLE_SR),
        "--rms_mix_rate", str(RMS_MIX_RATE),
        "--protect", str(PROTECT),
    ]

    result = subprocess.run(command, cwd=ROOT_DIR, capture_output=True, text=True)
    if result.returncode != 0 or not os.path.exists(output_path):
        logger.error(
            "Conversion failed (exit %s). Last output:\n%s",
            result.returncode,
            last_lines(result.stderr),
        )
        warn(i18n("Conversion failed. Check the console for details."))
        return no_audio_update, None, i18n("Conversion failed. Check the console for details.")

    logger.info("Conversion finished: %s", output_path)
    return (
        {"choices": show_audio(), "__type__": "update", "value": output_name},
        output_path,
        i18n("Conversion finished."),
    )


def stereo(audio, delay_ms=0.6):
    """Turn a mono result into a stereo preview by delaying the left channel slightly."""
    if audio is None:
        return None
    sample_rate, samples = audio
    samples = np.asarray(samples)
    if samples.ndim != 1:
        return audio  # already multi-channel

    if np.issubdtype(samples.dtype, np.floating):
        samples = (np.clip(samples, -1.0, 1.0) * 32767).astype(np.int16)
    else:
        samples = samples.astype(np.int16)

    delay = int(sample_rate * (delay_ms / 1000.0))
    left = np.zeros_like(samples)
    if delay == 0:
        left[:] = samples
    elif delay < len(samples):
        left[delay:] = samples[:-delay]
    return sample_rate, np.column_stack((left, samples))


def upload_file(file):
    path = getattr(file, "name", file)
    if not path:
        return {"choices": show_audio(), "__type__": "update"}

    filename = os.path.basename(path)
    if os.path.splitext(filename)[1].lower() not in AUDIO_EXTENSIONS:
        warn(i18n("Unsupported audio format."))
        return {"choices": show_audio(), "__type__": "update"}

    os.makedirs(AUDIO_DIR, exist_ok=True)
    shutil.copy2(path, os.path.join(AUDIO_DIR, filename))
    return {"choices": show_audio(), "__type__": "update", "value": filename}


def unique_path(folder, filename):
    """folder/filename, or folder/name_2.ext, name_3.ext ... when that already exists."""
    stem, ext = os.path.splitext(filename)
    path = os.path.join(folder, filename)
    number = 2
    while os.path.exists(path):
        path = os.path.join(folder, f"{stem}_{number}{ext}")
        number += 1
    return path


def save_recording(file):
    """Every microphone recording is called audio.wav; keep each one under its own name."""
    path = getattr(file, "name", file)
    if not path:
        return {"choices": show_audio(), "__type__": "update"}
    os.makedirs(AUDIO_DIR, exist_ok=True)
    name = f"recording_{datetime.now():%Y%m%d_%H%M%S}{os.path.splitext(path)[1] or '.wav'}"
    shutil.copy2(path, os.path.join(AUDIO_DIR, name))
    return {"choices": show_audio(), "__type__": "update", "value": name}


def refresh():
    return (
        {"choices": show_audio(), "__type__": "update"},
        {"choices": show_available(WEIGHTS_DIR, ".pth"), "__type__": "update"},
        {"choices": show_available(LOGS_DIR), "__type__": "update"},
        {"choices": [n for n in show_audio() if n], "__type__": "update"},
    )


def update_audio_player(choice):
    return os.path.join(AUDIO_DIR, choice) if choice else None


# ----------------------------------------------------------------------------
# Batch conversion
# ----------------------------------------------------------------------------

def collect_batch_sources(files, picked):
    """Resolve uploaded files and files picked from audios/ into [(label, path)].

    Picked names are reduced to their base name, so nothing outside audios/ can be read.
    Unsupported file types, missing files and duplicates are left out (counted in `skipped`).
    """
    sources, skipped, seen = [], 0, set()

    def add(label, path):
        nonlocal skipped
        key = os.path.abspath(path)
        if key in seen or not os.path.isfile(path) or not label.lower().endswith(AUDIO_EXTENSIONS):
            skipped += 1
            return
        seen.add(key)
        sources.append((label, path))

    for item in files or []:
        path = getattr(item, "name", item)
        if path:
            add(os.path.basename(getattr(item, "orig_name", None) or path), path)
    for name in picked or []:
        if name:
            add(os.path.basename(name), os.path.join(AUDIO_DIR, os.path.basename(name)))
    return sources, skipped


def batch_convert(files, picked, model_name, index_name, index_rate, pitch, method):
    """Convert many files with one loaded model. A generator: it streams one line per file.

    A file that fails is reported and skipped; the rest are still converted. The results
    go to audios/batch_<time>/ and, when there is more than one, also into a zip.
    """
    if not model_name:
        warn(i18n("Please select a voice model first."))
        yield i18n("Please select a voice model first."), None
        return
    sources, skipped = collect_batch_sources(files, picked)
    if not sources:
        warn(i18n("Please add at least one audio file."))
        yield i18n("Please add at least one audio file."), None
        return

    lines = []

    def say(text):
        lines.append(text)
        return "\n".join(lines)

    index_path = find_index_file(index_name)
    if not index_path:
        warn(i18n("Could not find a matching index file."))
    try:
        vc.get_vc(model_name)  # load the model once for the whole batch
    except Exception as error:
        log_failure(f"Could not load model {model_name}", error)
        yield say(i18n("Could not load the voice model. Check the console for details.")), None
        return

    stamp = f"{datetime.now():%Y%m%d%H%M%S}"
    out_dir = unique_path(AUDIO_DIR, f"batch_{stamp}")  # two batches in one second must not share a folder
    os.makedirs(out_dir)
    model_stem = os.path.splitext(model_name)[0]
    total = len(sources)
    header = i18n("Converting {count} file(s)...").format(count=total)
    if skipped:
        header += " " + i18n("({count} skipped: unsupported, missing or duplicate)").format(count=skipped)
    yield say(header), None

    results, failed = [], 0
    for number, (label, path) in enumerate(sources, 1):
        started = time.time()
        try:
            info, output = vc.vc_single(
                0, path, int(pitch), None, method, index_path, None, float(index_rate),
                FILTER_RADIUS, RESAMPLE_SR, RMS_MIX_RATE, PROTECT,
            )
            sample_rate, audio = output if output else (None, None)
            if audio is None:
                raise RuntimeError(last_lines(info, 1) or "no audio returned")
            target = unique_path(out_dir, f"{os.path.splitext(label)[0]}_{model_stem}.wav")
            wavfile.write(target, sample_rate, audio)
            results.append(target)
            line = f"[{number}/{total}] {label}: {i18n('done')} ({time.time() - started:.1f}s)"
        except Exception as error:
            failed += 1
            log_failure(f"Batch conversion failed for {label}", error)
            line = f"[{number}/{total}] {label}: {i18n('failed')} ({error})"
        yield say(line), None

    summary = i18n("{ok} converted, {bad} failed.").format(ok=len(results), bad=failed)
    deliver = list(results)
    if len(results) > 1:
        archive = os.path.join(out_dir, f"converted_{stamp}.zip")
        with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as bundle:
            for item in results:
                bundle.write(item, os.path.basename(item))
        deliver.insert(0, archive)
    if results:
        summary += " " + i18n("Saved in {folder}").format(folder=os.path.relpath(out_dir, ROOT_DIR))
    yield say(summary), deliver or None


# ----------------------------------------------------------------------------
# UI
# ----------------------------------------------------------------------------

def build_ui(catalog):
    with gr.Blocks(title="AsukaRVC PlayGround") as app:
        gr.Markdown(f"# {i18n('AsukaRVC PlayGround')} 🎮")

        with gr.Row():
            with gr.Column():
                with gr.Tabs():
                    with gr.TabItem(i18n("1. Choose a voice model")):
                        model_picker = gr.Dropdown(label=i18n("Model:"),choices=show_available(WEIGHTS_DIR, ".pth"),value=show_available(WEIGHTS_DIR, ".pth")[0],interactive=True,allow_custom_value=True)
                        index_picker = gr.Dropdown(label=i18n("Index:"),choices=show_available(LOGS_DIR),value=show_available(LOGS_DIR)[0],interactive=True,allow_custom_value=True)
                        model_picker.change(
                            fn=load_model,
                            inputs=[model_picker, index_picker],
                            outputs=[index_picker],
                        )

                    with gr.TabItem(i18n("Or download a model here")):
                        url = gr.Textbox(label=i18n("Paste the URL here:"),value="",placeholder=i18n("(i.e. https://huggingface.co/repo/model/resolve/main/model.zip)"))
                        model_rename = gr.Textbox(label=i18n("Name your model:"), placeholder="My-Model", value="")
                        download_button = gr.Button(i18n("Download"))
                        selected_import = gr.Dropdown(choices=list(catalog.keys()),label=i18n("OR search models (quality unknown)"))
                        import_model = gr.Button(i18n("Download"))

                    with gr.TabItem(i18n("Advanced")):
                        index_rate = gr.Slider(label=i18n("Index Rate"), minimum=0, maximum=1, value=0.66, step=0.01)
                        pitch = gr.Slider(label=i18n("Pitch (-12 lowers an octave, 0 keeps the original pitch, 12 raises an octave):"),minimum=-12, maximum=12, step=1, value=0, interactive=True)
                        method = gr.Dropdown(label=i18n("Method:"), choices=["rmvpe", "fcpe"], value="rmvpe")

        with gr.Row():
            with gr.Column():
                with gr.Tabs():
                    with gr.TabItem(i18n("2. Choose an audio file")):
                        recorder = gr.Microphone(label=i18n("Record audio here..."), type="filepath")
                        audio_picker = gr.Dropdown(label="", choices=show_audio(), value="", interactive=True)
                        recorder.stop_recording(save_recording, inputs=[recorder], outputs=[audio_picker])

                    with gr.TabItem(i18n("Or upload a new file here")):
                        # Gradio 3 accepts "file", "binary" or "bytes"
                        dropbox = gr.File(label=i18n("Drop an audio file here."),file_types=list(AUDIO_EXTENSIONS),type="file")
                        dropbox.upload(fn=upload_file, inputs=[dropbox], outputs=[audio_picker])


        with gr.Row():
                audio_refresher = gr.Button(i18n("Refresh"))
                convert_button = gr.Button(i18n("Convert"), variant="primary")

        with gr.Row():
            status = gr.Textbox(label=i18n("Status"), value="", interactive=False)

        with gr.Accordion(i18n("Batch conversion"), open=False):
            gr.Markdown(i18n("Convert many files in one go with the model and settings chosen above."))
            batch_files = gr.Files(label=i18n("Drop several audio files here."), file_types=list(AUDIO_EXTENSIONS))
            batch_pick = gr.Dropdown(label=i18n("Or pick files already in the audios folder:"), choices=[n for n in show_audio() if n], multiselect=True, interactive=True)
            batch_button = gr.Button(i18n("Convert all"), variant="primary")
            batch_status = gr.Textbox(label=i18n("Batch progress"), lines=8, max_lines=16, interactive=False)
            batch_results = gr.Files(label=i18n("Converted files"))

        with gr.Row():
            with gr.Tabs():
                with gr.TabItem(i18n("Original")):
                    audio_player = gr.Audio(interactive=False)  # numpy input so stereo() gets (sr, samples)
                    audio_picker.change(fn=update_audio_player, inputs=[audio_picker], outputs=[audio_player])
                with gr.TabItem(i18n("Stereo")):
                    stereo_player = gr.Audio(interactive=False)
                    audio_player.change(fn=stereo, inputs=[audio_player], outputs=[stereo_player])

        # Event wiring
        download_button.click(
            fn=download_from_url,
            inputs=[url, model_rename],
            outputs=[status, model_picker],
        )
        import_model.click(
            fn=lambda name: import_from_catalog(catalog, name),
            inputs=[selected_import],
            outputs=[status, model_picker],
        )
        audio_refresher.click(fn=refresh, inputs=[], outputs=[audio_picker, model_picker, index_picker, batch_pick], api_name="refresh")
        convert_button.click(
            fn=convert,
            inputs=[audio_picker, model_picker, index_picker, index_rate, pitch, method],
            outputs=[audio_picker, audio_player, status],
            api_name="convert",
        )
        batch_button.click(
            fn=batch_convert,
            inputs=[batch_files, batch_pick, model_picker, index_picker, index_rate, pitch, method],
            outputs=[batch_status, batch_results],
            api_name="batch_convert",
        )

    return app


def main():
    global vc
    os.makedirs(AUDIO_DIR, exist_ok=True)
    ensure_default_assets()

    config = Config()
    vc = VC(config)

    catalog = load_model_catalog()
    app = build_ui(catalog)
    print("--------")
    print("AsukaRVC")
    print("--------")
    app.queue(max_size=20).launch(debug=True, share=True, allowed_paths=[AUDIO_DIR])


if __name__ == "__main__":
    main()
