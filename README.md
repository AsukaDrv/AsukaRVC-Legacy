<p align="center"><img src="assets/images/logo.png" alt="AsukaRVC" width="600"></p>

# AsukaRVC Legacy

AsukaRVC Legacy is a Retrieval-based Voice Conversion (RVC) project built on the original RVC architecture. It is not based on Applio or other forks.

## Highlights

- **ContentVec feature extractor** in pure PyTorch (`rvc/lib/contentvec.py`). No fairseq and no PyAV.
- **Two pitch methods**: RMVPE (default) and FCPE.
- **RMVPE High Register**: a toggle that raises the pitch ceiling for high-pitched voices.
- **Rei Ayanami inspired web UI theme** (silver-blue and crimson).
- **One-command installer**: the install script handles dependencies, so you never run `pip install -r` yourself.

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
├── install.sh / install.bat   # installers
├── requirements.txt           # dependency list, read by the installers
├── demo.py                    # web UI entry point
├── original.py                # legacy helpers used by demo.py
├── playground.py
├── tools/ez/                  # "easy" modules used by demo.py
│   ├── easytrain.py           # one-click training tab
│   ├── easyfuncs.py           # model download and UI helpers
│   └── easy_sync.py           # folder sync helper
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
├── assets/                    # pretrained models, UI images, and weights/ (final models and indexes)
├── logs/                      # intermediate training data and logs
├── audios/                    # drop input audio here for the web UI
└── samples/                   # sample audio and test tensors
```

## Credits

AsukaRVC Legacy stands on the work of many people and projects. Thank you to all of them.

**Project**

- AsukaDev: author and maintainer (see [LICENSE](LICENSE)).
- BF667: contributor (training fixes, the `tools/ez` easy modules, project docs).

**Original project and code adapted from other projects**

- [RVC-Project/Retrieval-based-Voice-Conversion-WebUI](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI): the original RVC, whose architecture, training pipeline and web UI this project is built on (MIT License).
- [Applio](https://github.com/IAHispano/Applio) by IAHispano: the RMVPE inference path (windowed extraction, chunked network pass, vectorised cents decoding) is adapted from `rvc/lib/predictors/RMVPE.py` and `chunking.py` (MIT License, Copyright (c) 2026 AI Hispano). See `rvc/lib/chunking.py`.
- [RVC-Models-Downloader](https://github.com/RVC-Project/RVC-Models-Downloader): the idea behind `rvc/lib/rvcmd.py`.
- [librosa](https://github.com/librosa/librosa): `get_rms` in `rvc/lib/slicer2.py` is obtained from librosa.
- [OpenAI Whisper](https://github.com/openai/whisper): the ffmpeg-based audio loading in `rvc/lib/audio.py` follows `whisper/audio.py`.
- [ASimilarityCalculatior](https://huggingface.co/JosephusCheung/ASimilarityCalculatior) by JosephusCheung: reference for `rvc/tools/cmd/calc_rvc_model_similarity.py`.

**Models and research**

- RMVPE: Wei et al., "RMVPE: A Robust Model for Vocal Pitch Estimation in Polyphonic Music" ([Dream-High/RMVPE](https://github.com/Dream-High/RMVPE)).
- ContentVec: Qian et al., "ContentVec: An Improved Self-Supervised Speech Representation by Disentangling Speakers" ([auspicious3000/contentvec](https://github.com/auspicious3000/contentvec)). Its HuBERT-base architecture is rebuilt in pure PyTorch in `rvc/lib/contentvec.py`.
- FCPE via [torchfcpe](https://github.com/CNChTu/FCPE) by CNChTu.
- VITS: Kim et al., "Conditional Variational Autoencoder with Adversarial Learning for End-to-End Text-to-Speech" ([jaywalnut310/vits](https://github.com/jaywalnut310/vits)), the basis of the synthesizer in `rvc/lib/infer_pack`.
- [Ultimate Vocal Remover](https://github.com/Anjok07/ultimatevocalremovergui) models, run through [python-audio-separator](https://github.com/nomadkaraoke/python-audio-separator) by nomadkaraoke.
- [WhisperSpeech](https://github.com/collabora/WhisperSpeech) by Collabora: optional text-to-speech used by `tools/ez/easyfuncs.py`.

**Libraries and hosting**

- [PyTorch](https://pytorch.org/), [Faiss](https://github.com/facebookresearch/faiss) (Meta), [Gradio](https://github.com/gradio-app/gradio) and the [sonic-coders/gradio3](https://github.com/sonic-coders/gradio3) fork used for Python 3.13 support, [ONNX Runtime](https://onnxruntime.ai/), [uv](https://github.com/astral-sh/uv), and every package listed in `requirements.txt`.
- Pretrained models are hosted on Hugging Face by Asukaa02, Rejekts and R-Kentaren (see `rvc/tools/download_models.py`).

If you think a credit is missing or wrong, please open an issue or a pull request.

## License

See [LICENSE](LICENSE).
