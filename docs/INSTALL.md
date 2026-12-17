# Installation

## 1. Prerequisites

- **ffmpeg** on your PATH.
- **NVIDIA GPU with CUDA** (recommended for training).

## 2. Get the preinstalled package

Download the archive from the Releases page and extract it. All packages are already in `pkg/python`. Start the app with `run.bat`.

### For maintainers

Build on the target OS (Windows or Linux): install uv, run the command below, then compress the whole project folder (including `pkg/python`) and share it, for example on the Releases page.

```bash
uv run --no-project pkg/build.py
```

## 3. Download the pretrained models

The app needs these files:

| File | Location |
| --- | --- |
| `hubert_base.pt` (ContentVec / HuBERT-base feature extractor) | `assets/hubert/` |
| `rmvpe.pt` (RMVPE pitch model) | `assets/rmvpe/` |
| RVC v1 / v2 pretrained generators and discriminators | `assets/pretrained/` and `assets/pretrained_v2/` |
| UVR5 vocal separation weights (optional) | `assets/uvr5_weights/` |

Download them automatically:

```bash
pkg\python\python.exe rvc\tools\download_models.py
```

Every file is checked against the SHA-256 hash in `.env`. A file with a mismatched hash is rejected, so a corrupted download never loads silently.

Without `hubert_base.pt` the app cannot extract features, and it will say so clearly instead of failing with a stack trace.

## 4. Start the web UI

```bash
run.bat
```

The UI opens in your browser. Use `--help` or check `config.py` for the port and browser options.

## Troubleshooting

- **`ContentVec checkpoint not found`**: run `pkg\python\python.exe rvc\tools\download_models.py`, or place `hubert_base.pt` in `assets/hubert/` by hand.
- **Out of memory on GPU**: lower the batch size during training, or use CPU for inference.
- **Model not listed in the dropdown**: put the `.pth` file in `assets/weights/`, and the matching `.index` file in `logs/` or `assets/indices/`.
