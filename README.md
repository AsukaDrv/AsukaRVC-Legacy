# AsukaRVC Legacy

AsukaRVC Legacy is a Retrieval-based Voice Conversion (RVC) project built on the original RVC architecture. It is not based on Applio or other forks.

## Requirements

- Python 3.13 (uv can install it for you)
- ffmpeg available on your PATH
- An NVIDIA GPU with CUDA is recommended for training. CPU inference works but is slow.

`fairseq` and `PyAV` (`av`) are **not** required. The ContentVec feature extractor is implemented in pure PyTorch in `rvc/lib/contentvec.py` and loads the original HuBERT/ContentVec checkpoint directly.

## Installation

We recommend [uv](https://docs.astral.sh/uv/). It installs the dependencies much faster than pip and can fetch Python 3.13 for you.

### Quick install with uv

Linux and macOS:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh   # only once, if uv is not installed
./install.sh
source .venv/bin/activate
```

Windows (PowerShell):

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"   # only once
install.bat
.venv\Scripts\activate
```

### Manual install with uv

```bash
uv venv --python 3.13 .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
uv pip install -r requirements.txt
```

### Manual install with pip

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
│   ├── infer_pack/     # Synthesizer models, attention, ONNX inference
│   ├── train/          # Losses, data utils, checkpoint processing
│   ├── jit/            # TorchScript export helpers
│   ├── contentvec.py   # ContentVec feature extractor (replaces fairseq)
│   ├── f0.py           # Pitch (F0) extraction: rmvpe and fcpe
│   ├── rmvpe.py        # RMVPE pitch model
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

The same command also downloads the original RVC v2 pretrained generators and discriminators (`D`/`G`/`f0D`/`f0G` for 32k, 40k and 48k) into `assets/pretrained_v2/`, from [R-Kentaren/Ultimate-RVC-Models](https://huggingface.co/buckets/R-Kentaren/Ultimate-RVC-Models/tree/pretrained_v2). Each file is checked against the SHA-256 in `.env`. A file that does not match is removed and reported. To use a mirror, set `RVC_PRETRAINED_BASE_URL` to its base URL.

## Logging and progress

Every entry point uses the same logger (`rvc/lib/logger.py`). Log lines are printed through tqdm, so they never break a progress bar.

- `RVC_LOG_LEVEL` sets the level: `DEBUG`, `INFO` (default), `WARNING`, `ERROR`.
- `RVC_LOG_FILE` also appends every record to a file, for example `RVC_LOG_FILE=logs/rvc.log`.
- `NO_COLOR` turns off colored console output.

Downloads (base models, model URLs, Google Drive, mega.nz) show a single progress line that updates in place instead of printing per-chunk output.

```bash
RVC_LOG_LEVEL=DEBUG RVC_LOG_FILE=logs/rvc.log python playground.py
```

## Language

The UI language is chosen in this order: the `RVC_LANG` environment variable, then your system locale, then English. Language codes are case-insensitive and short forms work (`en`, `id`, `id_ID`, `id-ID`). Missing translations fall back to English.

```bash
RVC_LANG=id_ID python demo.py         # Indonesian
RVC_LANG=en_US python playground.py   # English
```

Available locales are in `rvc/i18n/locale/`: en_US, id_ID, zh_CN, zh_TW, zh_HK, zh_SG, ja_JP, ko_KR, es_ES, fr_FR, it_IT, pt_BR, ru_RU, tr_TR.

To maintain translations:

```bash
python rvc/i18n/scan_i18n.py              # report keys used in code vs zh_CN
python rvc/i18n/scan_i18n.py --write      # add new keys to zh_CN
python rvc/i18n/locale_diff.py            # report each locale vs zh_CN
python rvc/i18n/locale_diff.py --fix      # add missing keys to each locale
```

## Usage

### Web UI

```bash
python demo.py
```

### PlayGround (simple UI)

`playground.py` is a smaller Gradio interface for quick conversions: pick a model, pick or record audio, convert, and download new models from a URL, Google Drive, mega.nz, or the built-in model list.

```bash
python playground.py
```

### Vocal separation models

The **Vocal Separation** tab lists every model from the audio-separator model list (MDX, VR, Demucs and MDXC/Roformer). Pick one from the dropdown, or type a file name to use a model that is not in the list. Use **Download model** to fetch a model in advance. Otherwise it downloads the first time you separate with it.

The **Leaderboard** tab shows the SDR scores (higher is better) for each model. You can filter by type, search by name, click a row to select it, and download it. The model list is cached in `assets/uvr5_weights/model_catalog.json` for 24 hours. When you are offline, the last cached list is used.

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

### Pitch (F0) extraction methods

Two methods are supported. Choose them in the UI or with `--f0method`:

- `rmvpe` (default): the RMVPE pitch model, from `assets/rmvpe/rmvpe.pt`. Training uses the GPU script when GPUs are selected.
- `fcpe`: the FCPE pitch model from [torchfcpe](https://pypi.org/project/torchfcpe/). Its weights are bundled in the package, so nothing extra is downloaded.

The older `pm`, `harvest`, `dio`, and `crepe` methods were removed.

### Training

Training can be started from the web UI. Each step (preprocessing, F0 extraction, feature extraction, training, index training) is also available as a standalone script under `rvc/modules/train/`.

## Notes on Python 3.13

- Gradio is installed from the [sonic-coders/gradio3](https://github.com/sonic-coders/gradio3) fork. The playground UI builds on Python 3.13 with it.
- faiss-cpu is pinned to `>=1.10.0`. Versions before 1.10 have no Python 3.13 wheels. pip and uv pick the newest build available for your platform.
- Only the `rmvpe` and `fcpe` pitch methods are kept. Models trained with the removed methods (`pm`, `harvest`, `dio`, `crepe`) may give slightly different results with the new methods.
- The standard library `audioop` module was removed in Python 3.13. The `audioop-lts` package is installed automatically by `requirements.txt` to provide it for `pydub`.
- Paths are built with `os.path.join` throughout, so the code runs the same on Windows, Linux and macOS.

## License

See [LICENSE](LICENSE).
