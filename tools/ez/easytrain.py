"""Helpers for the easy, one-click training flow of the web UI (see demo.py).

The Train tab only needs three things from the user: a model name, some audio
and a quality preset. This module does the rest: it keeps every model's audio
in its own folder, checks that the required base models exist, runs the four
training steps in order, streams readable progress, and stops with a clear
message when a step produced nothing instead of carrying on.
"""

import glob
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import traceback

import gradio as gr
import soundfile as sf
import torch

import original as o
from rvc.lib.contentvec import DEFAULT_CONTENTVEC_PATH, resolve_contentvec_path

# This file lives in <repo>/tools/ez/, so the repository root is two folders up.
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
AUDIO_EXT = (".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac", ".opus")

# label -> (total epochs, save every N epochs)
PRESETS = {
    "Quick test (20 epochs)": (20, 10),
    "Balanced (150 epochs)": (150, 25),
    "High quality (300 epochs)": (300, 50),
}
DEFAULT_PRESET = "Balanced (150 epochs)"
QUALITY_HELP = (
    "- **Quick test**: only checks that everything works end to end.\n"
    "- **Balanced**: a good default for most voices.\n"
    "- **High quality**: best results, needs 15+ minutes of clean audio and takes the longest."
)
STEPS = [
    "Preparing audio",
    "Extracting pitch and features",
    "Training the model",
    "Building the search index",
]

_lock = threading.Lock()
_stop = threading.Event()


def stop_training():
    """Stop button: end the running subprocesses and let the pipeline wrap up."""
    _stop.set()
    count = o.stop_all_processes()
    if count == 0 and not _lock.locked():
        _stop.clear()
        return "Nothing is running."
    return "🛑 Stopping..."


# ---------------------------------------------------------------- names, files

def clean_name(name):
    """Make a model name safe to use as a folder and file name."""
    return re.sub(r"[^\w\-.]+", "_", (name or "").strip()).strip("._")


def dataset_dir(name):
    return os.path.join(ROOT, "dataset", clean_name(name))


def audio_files(folder):
    if not folder or not os.path.isdir(folder):
        return []
    return sorted(
        os.path.join(folder, f)
        for f in os.listdir(folder)
        if f.lower().endswith(AUDIO_EXT)
    )


def preset_values(label):
    epochs, save_every = PRESETS.get(label, PRESETS[DEFAULT_PRESET])
    return epochs, save_every


# -------------------------------------------------------------------- dataset

def dataset_summary(name):
    n = clean_name(name)
    if not n:
        return "_Enter a model name first._"
    files = audio_files(dataset_dir(n))
    if not files:
        return "_No audio yet. Drop your files above._"
    total, unknown = 0.0, 0
    for path in files:
        try:
            total += sf.info(path).duration
        except Exception:
            unknown += 1
    minutes = total / 60
    text = "**%d file(s), %.1f min** of audio" % (len(files), minutes)
    if unknown:
        text += " (%d file(s) could not be measured)" % unknown
    if minutes < 3:
        text += "\n\n⚠️ Very little audio. Aim for at least 10 minutes of clean, dry speech or singing."
    elif minutes < 10:
        text += "\n\nℹ️ Fine for a first try. 10+ minutes usually sounds better."
    else:
        text += "\n\n✅ Good amount of audio."
    return text


def save_uploads(files, name):
    """Copy uploaded audio into dataset/<model name>/ so models never mix."""
    n = clean_name(name)
    if not n:
        gr.Warning("Enter a model name first.")
        return dataset_summary(name)
    if not files:
        return dataset_summary(n)
    dest = dataset_dir(n)
    os.makedirs(dest, exist_ok=True)
    for f in files:
        src = getattr(f, "name", f)
        base = os.path.basename(getattr(f, "orig_name", None) or src)
        if base.lower().endswith(AUDIO_EXT):
            shutil.copy2(src, os.path.join(dest, base))
    return dataset_summary(n)


def clear_dataset(name):
    n = clean_name(name)
    if n:
        shutil.rmtree(dataset_dir(n), ignore_errors=True)
    return dataset_summary(name)


def resolve_dataset(folder, name):
    """An explicit folder from Advanced wins; otherwise use the model's own folder."""
    folder = (folder or "").strip()
    return folder if folder else dataset_dir(name)


def preprocess_step(folder, name, sr, n_p):
    """Step-by-step 'Process' button (Advanced)."""
    yield from o.preprocess_dataset(resolve_dataset(folder, name), clean_name(name), sr, n_p)


# ----------------------------------------------------------------- pretrained

def _pretrained_path(letter, sr, if_f0, version):
    suffix = "" if version == "v1" else "_v2"
    prefix = "f0" if if_f0 else ""
    return os.path.abspath("assets/pretrained%s/%s%s%s.pth" % (suffix, prefix, letter, sr))


def default_pretrained(sr, letter, version="v2", if_f0=True):
    path = _pretrained_path(letter, sr, if_f0, version)
    return path if os.path.isfile(path) else ""


def pick_pretrained(value, letter, sr, if_f0, version):
    """Use the dropdown choice only if it matches the f0 setting; otherwise pick the right file."""
    auto = _pretrained_path(letter, sr, if_f0, version)
    if value and os.path.isfile(value) and os.path.basename(value) == os.path.basename(auto):
        return value
    return auto if os.path.isfile(auto) else ""


# ------------------------------------------------------------------ readiness

def readiness(sr, if_f0, version, f0method):
    """Return (markdown, ok). ok is False when a required model file is missing."""
    checks = [
        ("ContentVec feature extractor", os.path.isfile(resolve_contentvec_path(DEFAULT_CONTENTVEC_PATH))),
    ]
    if if_f0 and f0method == "rmvpe":
        checks.append(("RMVPE pitch model", os.path.isfile(os.path.join("assets", "rmvpe", "rmvpe.pt"))))
    checks.append(
        ("Pretrained model (%s, %s)" % (sr, version),
         bool(default_pretrained(sr, "G", version, if_f0)) and bool(default_pretrained(sr, "D", version, if_f0)))
    )
    lines = ["%s %s" % ("✅" if ok else "❌", label) for label, ok in checks]
    if torch.cuda.is_available():
        lines.append("✅ GPU: %s" % torch.cuda.get_device_name(0))
    else:
        lines.append("⚠️ No GPU detected. Training on CPU is extremely slow; on Colab switch the runtime to GPU.")
    ok = all(c for _, c in checks)
    text = "  \n".join(lines)
    if not ok:
        text += "\n\n**Some models are missing. Press “Download missing models” below.**"
    return text, ok


def readiness_md(sr, if_f0, version, f0method):
    return readiness(sr, if_f0, version, f0method)[0]


def download_required(sr, if_f0, version, f0method):
    """Run rvc/tools/download_models.py and stream its output."""
    lines = []
    proc = subprocess.Popen(
        [sys.executable, os.path.join("rvc", "tools", "download_models.py")],
        cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    for line in proc.stdout:
        line = line.replace("\r", "\n").strip().splitlines()
        if line:
            lines.append(line[-1])
            yield "\n".join(lines[-15:]), gr.update()
    code = proc.wait()
    lines.append("Done." if code == 0 else "Some downloads failed. Check your connection and try again.")
    yield "\n".join(lines[-15:]), readiness_md(sr, if_f0, version, f0method)


# -------------------------------------------------------------------- results

def collect_results(name):
    n = clean_name(name)
    files = sorted(glob.glob(os.path.join(ROOT, "assets", "weights", n + "*.pth")))
    # The finished index is saved next to the model, in assets/weights/.
    files += sorted(glob.glob(os.path.join(ROOT, "assets", "weights", "added_*_" + n + "_*.index")))
    if not files:
        gr.Warning("No model files for “%s” yet. Train it first." % n)
    return files


def _tail(text, count=14):
    rows = [r for r in (text or "").replace("\r", "\n").splitlines() if r.strip()]
    return "\n".join(rows[-count:])


def _has_files(folder):
    return os.path.isdir(folder) and len(os.listdir(folder)) > 0


# ------------------------------------------------------------------- training

def easy_train(
    name, epochs, save_every, batch_size, f0method, cache_gpu, sr, if_f0, version,
    n_cpu, gpus_f0, gpus_train, gpus_rmvpe, spk_id, pre_g, pre_d, save_latest,
    save_every_weights, folder,
):
    """Run preprocess, feature extraction, training and index building in one go."""
    raw_name = name
    name = clean_name(name)
    epochs, save_every, batch_size, spk_id = int(epochs), int(save_every), int(batch_size), int(spk_id)

    def render(current, tail="", note=""):
        rows = []
        for i, title in enumerate(STEPS):
            mark = "✅" if i < current else ("⏳" if i == current else "▫️")
            rows.append("%s Step %d/%d  %s" % (mark, i + 1, len(STEPS), title))
        out = "Model: %s   |   %d epochs\n%s" % (name, epochs, "\n".join(rows))
        if tail:
            out += "\n\n" + tail
        if note:
            out += "\n\n" + note
        return out

    def stopped(current):
        note = "🛑 Stopped. Press Start training to continue; training resumes from the last saved checkpoint if there is one."
        return render(current, note=note), gr.update()

    def fail(current, message, tail=""):
        return render(current, tail, "❌ " + message), gr.update()

    # ---- checks before anything starts
    if not name:
        yield "❌ Enter a model name first.", gr.update()
        return
    dataset = resolve_dataset(folder, name)
    if not audio_files(dataset):
        yield "❌ No audio found in %s. Drop your recordings into the upload box first." % dataset, gr.update()
        return
    text, ready = readiness(sr, if_f0, version, f0method)
    if not ready:
        yield "❌ Setup is not complete yet.\n\n" + text.replace("  \n", "\n"), gr.update()
        return
    if not _lock.acquire(blocking=False):
        yield "⏳ A training run is already in progress. Wait for it to finish.", gr.update()
        return

    try:
        _stop.clear()
        if name != (raw_name or "").strip():
            gr.Info("Model name saved as “%s”." % name)
        exp = os.path.join(ROOT, "logs", name)
        feat_dir = os.path.join(exp, "3_feature256" if version == "v1" else "3_feature768")
        pre_g = pick_pretrained(pre_g, "G", sr, if_f0, version)
        pre_d = pick_pretrained(pre_d, "D", sr, if_f0, version)

        # ---- step 1: preprocess
        yield render(0), gr.update()
        last = ""
        for last in o.preprocess_dataset(dataset, name, sr, n_cpu):
            yield render(0, _tail(last)), gr.update()
        if _stop.is_set():
            yield stopped(0)
            return
        if not _has_files(os.path.join(exp, "0_gt_wavs")):
            yield fail(0, "No audio could be processed. Check that the files are valid and not silent.", _tail(last))
            return

        # ---- step 2: pitch and features
        yield render(1), gr.update()
        for last in o.extract_f0_feature(gpus_f0, n_cpu, f0method, if_f0, name, version, gpus_rmvpe):
            yield render(1, _tail(last)), gr.update()
        if _stop.is_set():
            yield stopped(1)
            return
        if not _has_files(feat_dir):
            yield fail(1, "Feature extraction produced nothing. See the log above.", _tail(last))
            return

        # ---- step 3: training, with the training log streamed while it runs
        yield render(2), gr.update()
        outcome = {}

        def run_training():
            try:
                outcome["msg"] = o.click_train(
                    name, sr, if_f0, spk_id, save_every, epochs, batch_size, save_latest,
                    pre_g, pre_d, gpus_train, cache_gpu, save_every_weights, version,
                )
            except Exception:
                outcome["error"] = traceback.format_exc()

        worker = threading.Thread(target=run_training, daemon=True)
        worker.start()
        train_log = os.path.join(exp, "train.log")
        while worker.is_alive():
            tail = ""
            if os.path.isfile(train_log):
                with open(train_log, "r", errors="ignore") as fh:
                    tail = _tail(fh.read()[-4000:], 10)
            yield render(2, tail or "Starting up..."), gr.update()
            time.sleep(1)
        if _stop.is_set():
            yield stopped(2)
            return
        if "error" in outcome:
            yield fail(2, "Training crashed.", _tail(outcome["error"]))
            return
        # click_train() reports a failed run through its message. Checking only for a model file
        # would accept an old model with the same name left over from an earlier run.
        train_failed = str(outcome.get("msg", "")).startswith(o.TRAIN_FAILED_PREFIX)
        if train_failed or not glob.glob(os.path.join(ROOT, "assets", "weights", name + "*.pth")):
            tail = ""
            if os.path.isfile(train_log):
                with open(train_log, "r", errors="ignore") as fh:
                    tail = _tail(fh.read()[-4000:], 10)
            yield fail(2, "Training did not produce a model. See the log above.", tail)
            return

        # ---- step 4: index
        yield render(3), gr.update()
        for last in o.train_index(name, version):
            yield render(3, _tail(last)), gr.update()

        if _stop.is_set():
            yield stopped(3)
            return
        files = collect_results(name)
        yield render(4, note="🎉 Done! Your files are listed below. Use the model in the Inference tab."), files
    finally:
        _stop.clear()
        _lock.release()
