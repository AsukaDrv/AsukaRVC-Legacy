# Usage

## Web UI

Start it with `python demo.py`. The UI has these tabs:

- **Inference**: convert an audio file with a trained voice model.
- **Vocal Separation (UVR5)**: split vocals from the instrumental.
- **Training**: preprocess a dataset, extract features, train a model, and build the index.
- **Playground / Tools**: model info, merging, and small-model export.

### Converting a voice

1. Pick a model in **Model Voice**. Click refresh if your new model is not listed.
2. Upload audio, or put a file in `audios/` and click refresh.
3. Set **Transpose** (in semitones). Use `+12` to move one octave up.
4. Choose a pitch method in **General Settings** → **Method**:
   - `rmvpe`: the default and the most accurate for speech and singing.
   - `fcpe`: a fast alternative.
5. Turn on **RMVPE High Register** when the voice is very high (for example a child or a soprano). Leave it off otherwise.
6. Click **Convert**.

### Index strength

**Index Strength** controls how much the trained `.index` file pulls the output toward the training voice. Start at `0.5`. Lower it if the result sounds artificial, and raise it if the result loses the target timbre.

### Breathiness protection

**Breathiness Protection** keeps breaths and unvoiced consonants. `0.33` is a good default. Set it to `0.5` to turn the protection off.

## Command-line tools

Single-file inference:

```bash
python rvc/tools/cmd/infer_cli.py --help
```

Batch inference over a folder:

```bash
python rvc/tools/cmd/infer_batch_rvc.py --help
```

Build an index for a trained model:

```bash
python rvc/tools/cmd/train-index-v2.py --help
```

Each command accepts `--f0method rmvpe|fcpe`. The CLI tools do not expose High Register yet, so use the web UI for high-pitched voices.

## Training

1. Put your clean, single-speaker recordings in a folder. Around 10 minutes is a practical minimum; more gives better quality.
2. In **Training**, give the experiment a name, choose the sample rate and version, and point to the dataset.
3. Run **Preprocess**, then **Extract features** (the pitch method is chosen here too), then **Train**.
4. Build the index with **Train index**.
5. The finished model goes to `assets/weights/` and the index to `logs/`.

## Training the easy way

Open the **Train** tab:

1. Type a model name and drop in clean recordings of one voice. The audio is kept in `dataset/<model name>/`, so models never mix.
2. Pick a quality preset (or set the epochs yourself).
3. Press **Start training**. The app prepares the audio, extracts pitch and features, trains the model and builds the index, and shows the progress live. If a step produces nothing, it stops and tells you why.

The setup panel at the top shows whether the ContentVec, RMVPE and pretrained models are present; **Download missing models** fetches them. The **Advanced settings and step-by-step** section keeps the individual stages and every option for people who want them.
