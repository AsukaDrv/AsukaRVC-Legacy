import os
import platform
import subprocess
import warnings

import librosa
import numpy as np

# container -> (ffmpeg muxer, audio codec)
_OUTPUT_FORMATS = {
    "m4a": ("mp4", "aac"),
    "mp4": ("mp4", "aac"),
    "aac": ("adts", "aac"),
    "ogg": ("ogg", "libvorbis"),
    "mp3": ("mp3", "libmp3lame"),
    "flac": ("flac", "flac"),
    "wav": ("wav", "pcm_s16le"),
}


def wav2(input_path, output_path, format):
    """Re-encode any audio file to another format by calling the ffmpeg CLI directly."""
    muxer, codec = _OUTPUT_FORMATS.get(format, (format, None))
    command = ["ffmpeg", "-nostdin", "-y", "-loglevel", "error", "-i", input_path, "-vn"]
    if codec:
        command += ["-c:a", codec]
    command += ["-f", muxer, output_path]
    try:
        subprocess.run(command, check=True, capture_output=True)
    except subprocess.CalledProcessError as error:
        raise RuntimeError(
            f"ffmpeg failed converting {input_path} to {format}: {error.stderr.decode(errors='replace')}"
        ) from error


def load_audio(file, sr):
    """Decode, down-mix to mono and resample any audio file to float32 at `sr`."""
    try:
        file = clean_path(file)
        with warnings.catch_warnings():
            # librosa reads with soundfile first and falls back to audioread for formats such as
            # m4a. The fallback works but prints deprecation warnings on every call.
            warnings.simplefilter("ignore", category=UserWarning)
            warnings.simplefilter("ignore", category=FutureWarning)
            audio, _ = librosa.load(file, sr=sr, mono=True)
    except Exception as e:
        raise RuntimeError(f"Failed to load audio: {e}") from e

    return np.ascontiguousarray(audio, dtype=np.float32).flatten()


def clean_path(path_str):
    if platform.system() == "Windows":
        path_str = path_str.replace("/", os.sep)
    return path_str.strip(" ").strip('"').strip("\n").strip('"').strip(" ")
