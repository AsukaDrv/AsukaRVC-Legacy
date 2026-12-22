# Installation

## 1. Prerequisites

- **Python 3.13.** uv downloads it automatically if it is missing.
- **uv**, the fast Python package manager. Install it once:
  - Linux and macOS: `curl -LsSf https://astral.sh/uv/install.sh | sh`
  - Windows: `powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"`
- **ffmpeg** on your PATH. Audio is loaded with librosa (wav, flac, ogg and most mp3 files need nothing else); ffmpeg is used to export mp3, m4a and ogg, and to read formats librosa cannot decode itself, such as m4a.
- **NVIDIA GPU with CUDA** (recommended for training). CPU inference works but is slow.

## 2. Install the dependencies

You do not need to pass `-r requirements.txt` yourself. The installers read the dependency list from `requirements.txt`.

| OS | Command |
| --- | --- |
| Linux / macOS | `./install.sh` |
| Windows | `install.bat` |

Both create a virtual environment in `.venv/` and install everything into it.

Activate the environment before running anything:

- Linux / macOS: `source .venv/bin/activate`
- Windows: `.venv\Scripts\activate`

### Manual install (advanced)

If you prefer to manage the environment yourself:

```bash
uv venv --python 3.13 .venv
source .venv/bin/activate
uv pip install -r requirements.txt
```

## 3. Download the pretrained models

The app needs these files:

| File | Location |
| --- | --- |
| `contentvec_base.pt` (ContentVec feature extractor) | `assets/contentvec/` |
| `rmvpe.pt` (RMVPE pitch model) | `assets/rmvpe/` |
| RVC v1 / v2 pretrained generators and discriminators | `assets/pretrained/` and `assets/pretrained_v2/` |
| UVR5 vocal separation weights (optional) | `assets/uvr5_weights/` |

Download them automatically:

```bash
python rvc/tools/download_models.py
```

Every file is checked against the SHA-256 hash in `.env`. A file with a mismatched hash is rejected, so a corrupted download never loads silently.

Without `contentvec_base.pt` the app cannot extract features, and it will say so clearly instead of failing with a stack trace.

## 4. Start the web UI

```bash
python demo.py
```

The UI opens in your browser. Use `--help` or check `config.py` for the port and browser options.

## Troubleshooting

- **`ContentVec checkpoint not found`**: run `python rvc/tools/download_models.py`, or place `contentvec_base.pt` in `assets/contentvec/` by hand.
- **Checksum mismatch (RMVPE, ContentVec or pretrained)**: `download_models.py` downloads from the Asukaa02/VC-bucket Hugging Face bucket first, tries the other sources if needed, and keeps the first file whose SHA-256 matches `.env`. If every source fails it prints the expected and the received hash and whether it got a web page instead of the model; run it again later. Set `RVC_SKIP_CHECKSUM=1` only if you trust the source.
- **`uv: command not found`**: install uv first (see section 1).
- **Out of memory on GPU**: lower the batch size during training, or use CPU for inference.
- **Model not listed in the dropdown**: put the `.pth` file in `assets/weights/`, and the matching `.index` file next to it in `assets/weights/` (indexes in `logs/` or `assets/indices/` are found too).
