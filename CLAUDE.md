# CLAUDE.md

Guidance for working in this repository (AsukaRVC Legacy, a Retrieval-based Voice Conversion project).

## Language rules

- All code must be in English: identifiers, comments, docstrings, log messages, user-facing strings and docs.
- Do not add new Chinese strings or new `i18n("...")` keys. Write plain English strings. Older code still uses Chinese i18n keys as lookup keys; leave those alone unless you are changing that feature.

## Layout

- `demo.py`: Gradio web UI entry point (`python demo.py`). It imports everything from `original.py`.
- `original.py`: core UI functions: `preprocess_dataset`, `extract_f0_feature`, `click_train`, `train_index`, `train1key`.
- `tools/ez/`: the "easy" modules imported by `demo.py` (`tools.ez.easytrain`, `tools.ez.easyfuncs`, `tools.ez.easy_sync`). `easytrain.py` is the simplified training flow and calls the functions in `original.py`. Run the app from the repository root so `original` and `rvc` are importable.
- `rvc/modules/train/`: standalone training scripts started as subprocesses: `preprocess.py`, `extract/*.py`, `extract_feature_print.py`, `train.py`.
- `rvc/lib/train/`: training helpers (`utils.py`, `data_utils.py`, `losses.py`, `mel_processing.py`, `process_ckpt.py`).
- `rvc/lib/infer_pack/`: model definitions. `rvc/modules/vc/`: inference.
- `rvc/configs/`: model configs (`v1/`, `v2/`) and `config.py`.
- `.env`: folder locations (`weight_root`, `index_root`, `outside_index_root`, ...).

## Where files go

- `logs/<experiment>/`: intermediate data (`0_gt_wavs`, `3_feature256|768`, `filelist.txt`, `config.json`, `G_*.pth`, `D_*.pth`, `train.log`, `trained_*.index`).
- `assets/weights/`: finished outputs. This holds the final model `<name>.pth` and the finished index `added_IVF*_Flat_nprobe_*_<name>_<version>.index`. Do not write the finished index to `logs/`.
- `logs/mute/` is tracked in git and is required by training. Everything else under `logs/` and `assets/weights/` is ignored.

## Training contract

- `rvc/modules/train/train.py` exits with code 0 only after the final model was saved. Any other code means the run failed or was stopped.
- `click_train()` returns a message that starts with `TRAIN_FAILED_PREFIX` (defined in `original.py`) when training failed. `train1key` and `tools/ez/easytrain.py` use it to stop instead of continuing to build the index. Keep that contract when you change either side.
- Checkpoints and the final model are written to a temporary file and then renamed (`os.replace`). Keep it that way so a stopped run never leaves a half-written `.pth` or `.index`.
- DataLoader workers default to `min(4, cpu_count)`. Set `RVC_NUM_WORKERS` to change it (`0` loads data in the main process). Lower it on machines with little RAM.

## Running and checking

- Install with `./install.sh` (Linux/macOS) or `install.bat` (Windows). Python 3.13, ffmpeg on PATH. Audio is loaded with librosa (`rvc/lib/audio.py: load_audio`); ffmpeg is still used for exporting formats (`wav2`) and as librosa's fallback decoder.
- There is no test suite. After changing training code, run `python -m py_compile` on the files you touched, then run `rvc/modules/train/train.py` for one or two epochs on a tiny dataset (CPU is fine, use `-bs 1` and `RVC_NUM_WORKERS=0`) and check that `assets/weights/<name>.pth` is produced and the process exits with code 0.
- `train.py` arguments: `-e` experiment, `-sr` sample rate, `-f0` 0/1, `-bs` batch size, `-te` total epochs, `-se` save every N epochs, `-l` keep only latest checkpoint, `-c` cache data on GPU, `-sw` save a weight file at every save point, `-v` version (`v1`/`v2`), `-g` GPUs, `-pg`/`-pd` pretrained G/D.

## Safety

- Never commit secrets (access tokens, passwords, `.env` files with private values) and never write them into files, remote URLs or git config.
