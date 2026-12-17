# AsukaRVC Legacy

AsukaRVC Legacy is a Retrieval-based Voice Conversion (RVC) project built on the original RVC architecture. It is not based on Applio or other forks.

## Highlights

- **ContentVec feature extractor** in pure PyTorch (`rvc/lib/contentvec.py`). No fairseq and no PyAV.
- **Two pitch methods**: RMVPE (default) and FCPE.
- **RMVPE High Register**: a toggle that raises the pitch ceiling for high-pitched voices.
- **Rei Ayanami inspired web UI theme** (silver-blue and crimson).
- **One-command installer**: dependencies are managed in `pkg/`, so you never run `pip install -r` yourself.

See [docs/FEATURES.md](docs/FEATURES.md) for details.

## Quick start

Requirements: Python 3.13 (uv can install it for you), ffmpeg on your PATH, and an NVIDIA GPU with CUDA for training (CPU inference works but is slow).

Linux and macOS:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh   # only once, if uv is not installed
./install.sh
source .venv/bin/activate
python demo.py
```

Windows (PowerShell):

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"   # only once
install.bat
.venv\Scripts\activate
python demo.py
```

The first run needs the pretrained models. Run `python rvc/tools/download_models.py` (see [docs/INSTALL.md](docs/INSTALL.md)).

## Documentation

- [docs/INSTALL.md](docs/INSTALL.md): installation, dependencies, and the required model files
- [docs/USAGE.md](docs/USAGE.md): using the web UI, the CLI tools, and training
- [docs/FEATURES.md](docs/FEATURES.md): what each feature does and when to use it

## Project layout

```
.
├── install.sh / install.bat   # entry points, delegate to pkg/
├── requirements.txt           # dependency list, read by the installers
├── pkg/                       # installer scripts
│   ├── install.sh
│   └── install.bat
├── demo.py                    # web UI entry point
├── original.py                # legacy helpers used by demo.py
├── easyfuncs.py / playground.py / easy_sync.py
├── rvc/                       # core package
│   ├── configs/               # training/inference configs (v1 and v2, 32k/40k/48k)
│   ├── i18n/                  # translations
│   ├── lib/                   # core library
│   │   ├── contentvec.py      # ContentVec feature extractor (replaces fairseq)
│   │   ├── f0.py              # pitch extraction: rmvpe and fcpe, High Register
│   │   ├── rmvpe.py           # RMVPE pitch model
│   │   ├── ui_theme.py        # Rei Ayanami Gradio theme
│   │   └── ...
│   ├── modules/               # vc, train, uvr5, onnx, ipex
│   └── tools/                 # cli tools, onnx demo, download_models.py
├── assets/                    # model weights (downloaded) and UI images
├── logs/                      # training output and index files
├── audios/                    # drop input audio here for the web UI
└── samples/                   # sample audio and test tensors
```

## Credits

- The RMVPE inference path (windowed extraction, chunked network pass, vectorised cents decoding) is adapted from [Applio](https://github.com/IAHispano/Applio) (`rvc/lib/predictors/RMVPE.py` and `chunking.py`), MIT License, Copyright (c) 2026 AI Hispano. See `rvc/lib/chunking.py`.

## License

See [LICENSE](LICENSE).
