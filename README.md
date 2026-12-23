# Echo: audio deepfake detection for anti-vishing

Echo decides whether a speech clip is **REAL** (a person) or **FAKE** (synthesised,
voice-cloned or otherwise spoofed). It is aimed at voice fraud, so it does not stop at
accuracy on one benchmark. It also asks:

1. **Does it generalise?** Train on ASVspoof 2019, test on corpora it has never seen.
2. **Does it survive a phone call?** Re-test after phone codecs, noise and resampling.
3. **Can it explain itself?** Highlight the parts of the spectrogram behind a FAKE verdict.

> **Status:** the pipeline is complete and tested on synthetic data. It has not been trained
> on the real corpora yet, so the results tables below are empty.

## Quick start (no downloads)

Needs Python 3.11+. ffmpeg is not required.

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt       # or requirements.lock.txt for the exact tested versions

bash scripts/run_dummy.sh             # data, 1-epoch training, all reports, explanation
python -m pytest                      # smoke tests
python demo/app.py --run runs/dummy_main   # http://127.0.0.1:7860
```

Dummy clips are noise, and dummy "fakes" are noise plus a 3 kHz tone. The run proves the code
works and nothing else, so its reports and demo are stamped as dummy.

## How it works

```
waveform ─► wav2vec 2.0 / XLS-R / WavLM ─► learned mix of layers ─► mean+std pooling ─► MLP ─► REAL / FAKE
waveform ─► LFCC ─► small CNN ─► REAL / FAKE                                        (baseline)
```

| Config | Front-end | Meant for |
|---|---|---|
| `baseline_lfcc.yaml` | LFCC + CNN (98k parameters) | comparison only |
| `main_wav2vec2.yaml` | `facebook/wav2vec2-base`, frozen | MacBook or any GPU |
| `main_xlsr_finetune.yaml` | `facebook/wav2vec2-xls-r-300m`, fine-tuned | cloud GPU |

| Folder | Contents |
|---|---|
| `configs/` | YAML configs; `base:` inherits from another file |
| `data/` | dataset adapters, loading, dataloaders |
| `models/` | front-end, back-ends, baseline, checkpoints, single-clip inference |
| `train/` | training loop |
| `eval/` | metrics, comparison table, cross-dataset and robustness harnesses |
| `explain/` | spectrogram saliency |
| `demo/` | Gradio app |
| `utils/` | config loading, seeding, device choice, logging |

## Real experiment

1. Get the data: [scripts/download_instructions.md](scripts/download_instructions.md), then
   check it with `python -m scripts.check_data`.
2. Run everything with `bash scripts/run_real.sh`, or step by step:

```bash
python -m train.train --config configs/baseline_lfcc.yaml
python -m train.train --config configs/main_wav2vec2.yaml   # downloads the pretrained model once

RUNS="runs/baseline_lfcc runs/main_wav2vec2"                # in zsh use ${=RUNS} below
python -m eval.results_table --runs $RUNS    # results/comparison.{md,csv}
python -m eval.cross_dataset --runs $RUNS    # results/cross_dataset.{md,csv}
python -m eval.robustness    --runs $RUNS    # results/robustness.{md,csv}

python -m explain.saliency --run runs/main_wav2vec2 --audio clip.wav --out why.png
python demo/app.py --run runs/main_wav2vec2
```

Any config value can be overridden, for example a quick trial on part of the data:

```bash
python -m train.train --config configs/main_wav2vec2.yaml \
  --set run_name=trial train.epochs=2 data.train.max_items=2000 data.dev.max_items=2000
```

A run folder holds the resolved config, library versions, log, per-epoch metrics, the best
checkpoint and per-clip evaluation scores. Evaluation uses the config saved **inside** the
checkpoint, so later edits to the YAML files do not affect old runs; use `--set` for that.

## Metrics

| Metric | Meaning |
|---|---|
| EER | Error rate where missed fakes equal false alarms. Lower is better; 50% is chance. Reported with a 95% bootstrap interval. |
| min t-DCF | Cost of the detector working alongside a speaker-verification system, using the ASVspoof 2019 cost model. Only exists for the full ASVspoof eval set. |
| AUC | Chance that a random fake scores as more fake than a random real clip. |
| Accuracy, precision, recall, confusion matrix | At one fixed threshold, with FAKE as the positive class. |

**The threshold is chosen on the ASVspoof dev set and never re-tuned on test data.** The
cross-dataset and robustness reports therefore show missed-fake and false-alarm rates as a
deployed detector would produce them. EER alone hides this, because it implicitly picks the best
threshold for each test set.

## Results

To be filled in from `results/*.md` after real training.

**In-domain (ASVspoof 2019 LA eval)**

| Model | EER % [95% CI] | min t-DCF | AUC | Accuracy % | Precision % | Recall % |
|---|---|---|---|---|---|---|
| baseline_lfcc | | | | | | |
| main_wav2vec2 | | | | | | |

**Cross-dataset (trained on ASVspoof 2019 LA)**

| Model | Tested on | EER % [95% CI] | Gap (pp) | Missed fakes % | False alarms % |
|---|---|---|---|---|---|
| baseline_lfcc | In-the-Wild | | | | |
| baseline_lfcc | WaveFake | | | | |
| main_wav2vec2 | In-the-Wild | | | | |
| main_wav2vec2 | WaveFake | | | | |

**Does it survive a real scam call? (EER %)**

| Condition | baseline_lfcc | main_wav2vec2 |
|---|---|---|
| Clean | | |
| Resampled 16k → 8k → 16k | | |
| Landline codec (G.711 A-law) | | |
| 2G mobile codec (GSM, 13 kbps) | | |
| Internet call codec (Opus, ~14 kbps) | | |
| MP3, 8 kbps | | |
| Noise, 20 / 10 / 5 / 0 dB SNR | | |
| Scam call (15 dB noise, then GSM) | | |

## Extending

- **New back-end (e.g. AASIST):** implement `(B, frames, dim) -> (B, 2)`, decorate it with
  `@register_backend("aasist")` in `models/backends.py`, set `model.backend.type: aasist`.
- **New dataset:** subclass `DatasetAdapter` in `data/adapters.py` and add it to the config.
- **New degradation:** add a class to `eval/degradations.py` and a condition to the config.

## Limitations

- **Benchmark shortcuts.** ASVspoof 2019 LA is known to have cues unrelated to synthesis, such
  as differing silence lengths. A low in-domain EER is weak evidence by itself.
- **WaveFake is narrow.** The included part has one speaker (LJSpeech) and vocoded copies of real
  recordings rather than full text-to-speech.
- **Simulated calls.** The codecs are real encoders, but packet loss, echo and handset
  microphones are not modelled, and the noise is synthetic pink noise rather than real rooms.
- **Explanations are approximate.** Saliency shows what the model reacted to, not proof of
  tampering.
- **Confidence is not calibrated.** The demo's percentage is a rescaled score.
- **Reproducibility.** Seeds fix the data order, crops, noise and initialisation. GPU and MPS
  kernels can still cause small differences between machines.

Echo is a research prototype and should not be the only safeguard against fraud.

## References

- Wang et al., *ASVspoof 2019: A large-scale public database of synthesized, converted and
  replayed speech*, 2020
- Müller et al., *Does Audio Deepfake Detection Generalize?*, 2022 (In-the-Wild)
- Frank & Schönherr, *WaveFake: A Data Set to Facilitate Audio Deepfake Detection*, 2021
- Baevski et al., *wav2vec 2.0*, 2020; Babu et al., *XLS-R*, 2021
- Kinnunen et al., *t-DCF: a Detection Cost Function for the Tandem Assessment of Spoofing
  Countermeasures and Automatic Speaker Verification*, 2018
- Jung et al., *AASIST*, 2022
