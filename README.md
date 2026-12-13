# AsukaRVC Legacy

AsukaRVC Legacy is a Retrieval-based Voice Conversion (RVC) project built on the original RVC architecture. It is not based on Applio or other forks.

## Requirements

- Python 3.13 or newer
- A C/C++ compiler (pyworld is built from source on Python 3.13)
- ffmpeg available on your PATH
- An NVIDIA GPU with CUDA is recommended for training. CPU inference works but is slow.

`fairseq` and `PyAV` (`av`) are **not** required. The ContentVec feature extractor is implemented in pure PyTorch in `rvc/lib/contentvec.py` and loads the original HuBERT/ContentVec checkpoint directly.

## Installation

```bash
python3.13 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Project layout

All RVC core code lives under the `rvc/` package:

```
rvc/
├── configs/            # Training/inference configs (v1 and v2, 32k/40k/48k)
├── i18n/               # Translations and locale files
├── lib/                # Core library
│   ├── infer_pack/     # Synthesizer models, attention, F0 predictors
│   ├── train/          # Losses, data utils, checkpoint processing
│   ├── jit/            # TorchScript export helpers
│   ├── contentvec.py   # ContentVec feature extractor (replaces fairseq)
│   ├── rmvpe.py        # RMVPE pitch extractor
│   └── rvcmd.py        # Asset checking helpers
├── modules/
│   ├── vc/             # Voice conversion pipeline
│   ├── train/          # Preprocessing, F0 and feature extraction, training
│   ├── uvr5/           # Vocal separation
│   ├── onnx/           # ONNX export
│   └── ipex/           # Intel XPU support
└── tools/
    ├── cmd/            # Command-line tools (inference, batch inference, index training)
    ├── onnx/           # ONNX inference demo and export
    └── web/            # Lightweight inference-only web UI
```

Top-level scripts:

- `demo.py` - main Gradio web UI
- `easyfuncs.py`, `easy_sync.py`, `playground.py` - helper scripts

## Downloading the base assets

Required pretrained models (HuBERT/ContentVec and RMVPE) are stored under `assets/`:

```bash
python rvc/tools/download_models.py
```

Expected checkpoint locations:

```
assets/hubert/hubert_base.pt   # ContentVec / HuBERT feature extractor
assets/rmvpe/rmvpe.pt          # RMVPE pitch extractor
```

Generator and discriminator pretrained weights go in `assets/pretrained/` (v1) and `assets/pretrained_v2/` (v2).

## Usage

### Web UI

```bash
python demo.py
```

### Command-line inference

```bash
python -m rvc.tools.cmd.infer_cli \
  --input_path input.wav \
  --opt_path output.wav \
  --model_name my_model.pth \
  --index_path added_index.index \
  --f0method rmvpe \
  --f0up_key 0 \
  --device cuda:0
```

Run `python -m rvc.tools.cmd.infer_cli --help` for the full list of options.

### Training

Training can be started from the web UI. Each step (preprocessing, F0 extraction, feature extraction, training, index training) is also available as a standalone script under `rvc/modules/train/`.

## Notes on Python 3.13

- The standard library `audioop` module was removed in Python 3.13. The `audioop-lts` package is installed automatically by `requirements.txt` to provide it for `pydub`.
- Paths are built with `os.path.join` throughout, so the code runs the same on Windows, Linux and macOS.

## License

See [LICENSE](LICENSE).
