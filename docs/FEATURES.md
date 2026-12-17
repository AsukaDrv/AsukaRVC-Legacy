# Features

## ContentVec feature extractor

RVC needs a content feature extractor. The original project used fairseq for this, which is hard to install on newer Python versions. AsukaRVC Legacy rebuilds the HuBERT-base / ContentVec network in pure PyTorch (`rvc/lib/contentvec.py`) and loads the original `hubert_base.pt` checkpoint directly. The conversion from fairseq key names is done in `convert_fairseq_state_dict`, and the load is strict, so a broken checkpoint fails with a clear message.

Result: no fairseq dependency, and it works on Python 3.13.

## Pitch methods: RMVPE and FCPE

- **RMVPE** (default): a robust, accurate pitch model. It works well for speech and singing.
- **FCPE**: a fast pitch model from `torchfcpe`. Use it when speed matters more than the last bit of accuracy.

Both return one value per 10 ms frame in Hz.

## RMVPE High Register

The pipeline quantises pitch into 255 coarse bins between 50 Hz and a ceiling. The default ceiling is 1100 Hz, which is right for most voices. For very high voices, pitch above the ceiling is squashed into the top bin, and the model loses detail.

Turning on **RMVPE High Register** raises the ceiling to 1800 Hz for this quantisation step. Use it for high-pitched voices. Leave it off otherwise, because a higher ceiling spreads the bins more thinly across the normal range.

The option is available in the web UI, and the `f0_max` value is also exposed by `rvc.lib.f0.f0_max_for(high_register)` for scripting.

## Rei Ayanami web UI theme

The UI uses a custom Gradio theme (`rvc/lib/ui_theme.py`). The palette is pale silver-blue for the panels and a crimson accent for buttons, sliders and the selected tab. Dark mode uses a deep navy background with a brighter crimson accent. Everything is set through CSS variables, so you can change the look without touching the Python code.

## Installer in pkg/

All dependencies are listed in `pkg/requirements.txt`. The installers in `pkg/` read that file, so you never need `pip install -r`. The root `install.sh` and `install.bat` only forward to the installers in `pkg/`.

## Vocal separation (UVR5)

Separates vocals from the instrumental using the models listed in the UVR5 tab. Results are saved to the folder you choose.

## Screenshots

The web UI screenshots belong in `docs/screenshots/`. Capture them with `python demo.py` and save them there. Each screenshot should show the Inference tab with the High Register option visible.
