# Deepfake Detector: audio deepfake detection for anti-vishing

Deepfake Detector decides whether a speech clip is **REAL** (a person) or **FAKE** (synthesised,
voice-cloned or otherwise spoofed). It is aimed at voice fraud, so it does not stop at
accuracy on one benchmark. It also asks:

1. **Does it generalise?** Test on corpora and speakers it has never heard.
2. **Does it survive a phone call?** Re-test after phone codecs, noise and resampling.
3. **Can it explain itself?** Highlight the parts of the spectrogram behind a FAKE verdict.

<!-- status:start (scripts/update_docs.py) -->
> **Status:** version 1 is live. Version 2 is training; its columns fill in when it is done.
<!-- status:end -->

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
| `main_wav2vec2_finetune.yaml` | the same, with its top 4 of 12 layers fine-tuned | GPU; default in the Kaggle notebook |
| `main_wav2vec2_v2.yaml` | fine-tuned as above, on more data and damaged audio | GPU; see [Version 2](#version-2) |
| `main_xlsr_finetune.yaml` | `facebook/wav2vec2-xls-r-300m`, fine-tuned | cloud GPU |

| Folder | Contents |
|---|---|
| `configs/` | YAML configs; `base:` inherits from another file |
| `data/` | dataset adapters, loading, dataloaders |
| `models/` | front-end, back-ends, baseline, checkpoints, single-clip inference |
| `train/` | training loop and augmentation |
| `splits/` | which speaker is in train, val or test |
| `eval/` | metrics, comparison tables, cross-dataset and robustness harnesses, calibration |
| `fakes/` | builds a dataset of cloned voices |
| `explain/` | spectrogram saliency |
| `demo/` | Gradio app |
| `api/` | FastAPI service behind the website, and its Dockerfile |
| `web/` | Next.js website |
| `utils/` | config loading, seeding, device choice, logging |

## Real experiment

1. Get the data: [scripts/download_instructions.md](scripts/download_instructions.md), then
   check it with `python -m scripts.check_data`.
2. Run everything with `bash scripts/run_real.sh`, or step by step as below. After an
   interruption, run the script again: training continues from the last finished epoch.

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

**On Kaggle's free GPU:** `notebooks/train_deepfake_detector_kaggle.ipynb` trains the fine-tuned
model, and `notebooks/test_kaggle.ipynb` then runs the cross-dataset test (In-the-Wild) and the
robustness test on it, without training. Each explains its setup at the top.

`notebooks/train_v2_kaggle.ipynb` trains version 2 and compares it with version 1.

Two options help when time is short: `eval.cross_dataset --reuse-in-domain` reads the saved
`eval/in_domain.json` instead of scoring the ASVspoof eval set again, and
`eval.robustness --max-hours H` stops between conditions and keeps the finished ones.

**Time.** On an Apple M3, the trial's speed (about 0.045 s per clip) implies roughly 75 minutes
per epoch for `main_wav2vec2` on the full data, so up to about 12 hours for 10 epochs, and close
to an hour for each pass over the eval set. The baseline takes minutes. Keep a laptop plugged in
with the lid open.

**Existing runs are protected.** Training into a folder that already holds a model stops with an
error unless you say what you want:

| Option | Effect |
|---|---|
| `--resume` | continue an interrupted run after its last finished epoch |
| `--overwrite` | delete the old run's model, log and evaluation, then start again |
| `--set run_name=NAME` | keep both |

Any config value can be overridden, for example a quick trial on part of the data:

```bash
python -m train.train --config configs/main_wav2vec2.yaml \
  --set run_name=trial train.epochs=2 data.train.max_items=2000 data.dev.max_items=2000
```

A run folder holds the resolved config, library versions, log, per-epoch metrics, the best
checkpoint (`best.pt`), the latest training state (`last.pt`, only needed for `--resume`) and
per-clip evaluation scores. Evaluation uses the config saved **inside** the
checkpoint, so later edits to the YAML files do not affect old runs; use `--set` for that.

## Version 2

Version 1 learned from clean ASVspoof recordings only. On compressed audio it called many real voices
fake, and in noise it missed most fakes ([results](#version-1-results)).
`configs/main_wav2vec2_v2.yaml` changes the training:

- **Damaged audio.** Half of the training clips, real and fake alike, get noise, a phone or
  internet codec, MP3 or a low sample rate (`train.augment`). Validation and test clips do not.
- **More data.** In-the-Wild and your own fakes are added when they are on disk. Real and fake
  count equally within each dataset, so the model can't use "sounds like dataset X" as a hint.
- **Speaker splits.** Those two datasets are divided by speaker: 60% train, 10% val, 30% test.
  The lists are in `splits/`; `in_the_wild.csv` is fixed, and `generated_fakes.csv` is created on
  first use and then kept, also when you add speakers. Testing on a speaker the run has already
  used stops with an error.
- **Cutoff and "unsure".** See [below](#cutoff-and-unsure).

```bash
python -m scripts.check_data --config configs/main_wav2vec2_v2.yaml
python -m train.train --config configs/main_wav2vec2_v2.yaml
python -m eval.compare --before runs/main_wav2vec2_finetune --after runs/main_wav2vec2_v2
```

`eval.compare` gives both models exactly the same clips and writes `results/before_after.{md,csv}`.
It covers unseen In-the-Wild speakers, unseen speakers of your own fakes, the ASVspoof eval set and
every robustness condition. Run it again after an interruption and it continues.

**Your own fakes** go into `data/raw/generated_fakes/`, as `real/<speaker>/clip.wav` and
`fake/<speaker>/clip.wav` (WAV, FLAC, MP3 or OGG). At least 3 speakers are needed. Use the same name
for a person's real and cloned voice, and include real clips recorded in a similar way. A
`meta.csv` with `file,speaker,label` columns can name the speakers instead of folders; an optional
`generator` column says which model made each fake.

`notebooks/make_fakes_kaggle.ipynb` builds such a set: LibriSpeech speakers (CC BY 4.0), and optionally
your own voice, cloned with Chatterbox (MIT), F5-TTS (weights CC BY-NC 4.0, so non-commercial use
only) and Qwen3-TTS (Apache-2.0). The clones read neutral sentences from `fakes/sentences.txt`.
VCTK is not used because ASVspoof 2019 was made from it. The set brings its own `splits.csv`, which
version 2 follows.

### Cutoff and unsure

The cutoff and the band of scores that get "unsure" are chosen on validation data, never on test
data, and saved in the checkpoint. Version 2 allows at most 2% missed fakes, averaged over the
validation datasets, and marks the 5% of validation clips closest to the cutoff as unsure. That is
a target on validation data, not a promise for other audio. Fewer missed fakes mean more false
alarms. To choose again without training:

```bash
python -m eval.calibrate --run runs/main_wav2vec2_v2 --method missed_fakes --target 0.01
python -m eval.calibrate --run runs/main_wav2vec2_v2 --method eer --unsure-share 0
```

This writes `calibration.json` into the run folder, and the evaluations, demo and API all follow it.
Delete the file to go back.

## Metrics

| Metric | Meaning |
|---|---|
| EER | Error rate where missed fakes equal false alarms. Lower is better; 50% is chance. Reported with a 95% bootstrap interval. |
| min t-DCF | Cost of the detector working alongside a speaker-verification system, using the ASVspoof 2019 cost model. Only exists for the full ASVspoof eval set. |
| AUC | Chance that a random fake scores as more fake than a random real clip. |
| Accuracy, precision, recall, confusion matrix | At one fixed threshold, with FAKE as the positive class. |
| Unsure | Share of clips inside the unsure band. The other metrics count them by the side they lean to. |

The best epoch is the one with the lowest dev EER, averaged over the validation datasets; dev loss
breaks ties.

**The threshold is chosen on validation data and never re-tuned on test data.** The
cross-dataset and robustness reports therefore show missed-fake and false-alarm rates as a
deployed detector would produce them. EER alone hides this, because it implicitly picks the best
threshold for each test set.

## Results

### Version 1 results

`main_wav2vec2_finetune`, trained on the full ASVspoof 2019 LA training set and tested on Kaggle with
`notebooks/test_kaggle.ipynb`. The cutoff comes from the ASVspoof dev set and is the same everywhere.

**In-the-Wild: audio from outside the training data**

| Tested on | Real / fake clips | EER % [95% CI] | AUC | Accuracy % | Balanced accuracy % | Missed fakes % | False alarms % |
|---|---|---|---|---|---|---|---|
| ASVspoof 2019 LA eval | 7,355 / 63,882 | 3.15 [2.95, 3.40] | 0.9959 | 89.47 | 94.03 | 11.71 | 0.22 |
| In-the-Wild | 19,963 / 11,816 | 23.54 [23.08, 24.04] | 0.8598 | 60.45 | 67.61 | 4.44 | 60.33 |

**Robustness: ASVspoof eval clips, damaged on purpose** (the same 1,032 real and 8,968 fake clips in
every row)

| Condition | EER % [95% CI] | Change (pp) | Missed fakes % | False alarms % |
|---|---|---|---|---|
| Original clips | 3.19 [2.61, 3.77] | - | 12.38 | 0.00 |
| Resampled to 8 kHz, no codec | 3.00 [2.50, 3.58] | -0.20 | 3.20 | 2.81 |
| Landline call (G.711) | 4.17 [3.41, 4.83] | +0.98 | 2.27 | 7.66 |
| 2G mobile call (GSM) | 10.29 [9.49, 11.14] | +7.10 | 0.47 | 60.66 |
| Low-quality MP3 (8 kbps) | 14.16 [13.25, 14.92] | +10.97 | 2.39 | 59.50 |
| Internet call (Opus) | 7.66 [6.87, 8.46] | +4.46 | 0.51 | 33.14 |
| Noise, 20 dB (light) | 7.75 [6.98, 8.92] | +4.56 | 65.27 | 0.00 |
| Noise, 10 dB (clear) | 14.36 [13.28, 15.41] | +11.16 | 96.70 | 0.00 |
| Noise, 5 dB (loud) | 17.16 [15.99, 18.22] | +13.97 | 99.98 | 0.00 |
| Noise, 0 dB (as loud as the voice) | 22.36 [21.22, 23.67] | +19.17 | 100.00 | 0.00 |
| Noisy room, then a 2G call | 15.70 [14.93, 17.05] | +12.51 | 55.97 | 0.00 |

**In plain English,** version 1 is good on clean recordings but fails in two opposite ways:

- **Compression makes real voices sound fake.** After a 2G call or a low-quality MP3, it calls about 6
  in 10 real voices fake, and about 1 in 3 after an internet call. A landline call does much less harm.
- **Noise makes fakes sound real.** Light background noise already lets about 2 in 3 fakes through, and
  loud noise lets nearly all of them through. With noise *and* a 2G call, the noise wins: it misses more
  than half of the fakes.

The EER hides much of this, because it assumes the best cutoff for each condition. With one fixed cutoff,
as in real use, compression pushes the scores towards fake and noise pushes them towards real.

In-the-Wild shows the first problem: 6 in 10 real voices are called fake. Those clips come from the
internet, so compression is a likely reason, but this test can't prove it.

### Trial results

Trained on 2,000 clips, with 2,000 dev and 2,000 eval clips, all from ASVspoof 2019 LA. This
checks that the models learn from real speech; it is not a final result.

| Model | EER % [95% CI] | AUC | Accuracy % | Missed fakes % | False alarms % |
|---|---|---|---|---|---|
| baseline_lfcc | 11.65 [10.38, 13.49] | 0.9408 | 81.15 | 20.90 | 0.97 |
| main_wav2vec2 | 2.91 [1.95, 4.36] | 0.9959 | 92.80 | 8.03 | 0.00 |

- Missed fakes are well above the EER for both models: the threshold chosen on dev is too lenient
  for the eval set, whose attacks are mostly not in the training data.
- The hardest attacks were A18 (48% EER) and A17 (24%) for the baseline, and A19 (12%) for the
  main model.

### Version 1 and version 2

Both on exactly the same clips. Nobody in the In-the-Wild and 2026 rows was heard in training.

<!-- summary:start (scripts/update_docs.py) -->
Version 1 is good on the benchmark it was built for and close to guessing on voices cloned with 2026 tools. Version 2 is trained to close that gap.
<!-- summary:end -->

<!-- tests:start (scripts/update_docs.py) -->
| Test | EER v1 | EER v2 | Missed fakes v1 | Missed fakes v2 | False alarms v1 | False alarms v2 |
|---|--:|--:|--:|--:|--:|--:|
| ASVspoof 2019 | 3.2% | *training* | 11.7% | *training* | 0.2% | *training* |
| In-the-Wild | 20.8% | *training* | 4.2% | *training* | 56.2% | *training* |
| My 2026 fakes | 48.1% | *training* | 61.7% | *training* | 31.9% | *training* |
<!-- tests:end -->

ASVspoof eval clips, damaged on purpose:

<!-- robustness:start (scripts/update_docs.py) -->
| Test | EER v1 | EER v2 | Missed fakes v1 | Missed fakes v2 | False alarms v1 | False alarms v2 |
|---|--:|--:|--:|--:|--:|--:|
| Undamaged | 3.2% | *training* | 12.4% | *training* | 0.0% | *training* |
| Phone-quality sound | 3.0% | *training* | 3.2% | *training* | 2.8% | *training* |
| Landline call | 4.2% | *training* | 2.3% | *training* | 7.7% | *training* |
| 2G mobile call | 10.3% | *training* | 0.5% | *training* | 60.7% | *training* |
| Internet call | 7.7% | *training* | 0.5% | *training* | 33.1% | *training* |
| Low-quality MP3 | 14.2% | *training* | 2.4% | *training* | 59.5% | *training* |
| Light noise | 7.8% | *training* | 65.3% | *training* | 0.0% | *training* |
| Clear noise | 14.4% | *training* | 96.7% | *training* | 0.0% | *training* |
| Loud noise | 17.2% | *training* | 100.0% | *training* | 0.0% | *training* |
| Noise as loud as the voice | 22.4% | *training* | 100.0% | *training* | 0.0% | *training* |
| Scam call | 15.7% | *training* | 56.0% | *training* | 0.0% | *training* |
<!-- robustness:end -->

## Website

`web/` is a Next.js site where anyone can upload or record a clip of up to a minute. The model runs **in the
visitor's browser**, on the graphics chip (WebGPU) or else the processor (WebAssembly). Nothing is
uploaded, there are no analytics, and there is no server to pay for:

| Part | Where | Cost |
|---|---|---|
| Website | Vercel, Hobby plan (non-commercial use) | free |
| Model file | stored in a GitHub Release, served by the website | free |
| Running the model | the visitor's device | free |

The first check downloads the model; the browser then keeps it. Audio is prepared exactly as in
training, in the same 4-second windows. The average of the windows gives
the verdict, with the same cutoff and "unsure" band as in Python. Overlapping windows, one second
apart, then fill in a timeline.

### Export and publish the model

```bash
pip install -r requirements-export.txt
python -m scripts.sample_in_the_wild        # once: a fixed 1,000-clip sample instead of all 8 GB
gh auth login                               # once
python -m scripts.export_web_model --run runs/main_wav2vec2_finetune --version v1 --publish
```

The export compares the smaller files with the original model on fixed clips from ASVspoof eval and
In-the-Wild. It uses int8 (8-bit weights), or fp16 if int8 moves the EER by more than 0.5 percentage
points on either. The model card is `cards/v1.md`.

The browser can't read a GitHub Release directly, because GitHub sends no CORS header for it. So the
site's build downloads the model from there (`web/scripts/fetch-model.mjs`), checks it and serves it
in 16 MB pieces from the site's own address. The model is not in git, which has a 100 MB file limit.
Vercel's free plan includes 100 GB of traffic a month, or roughly 700 first visits; return visits use
the browser's copy.

### Switch to version 2

Download `deepfake_detector_main_wav2vec2_v2.zip` from the Kaggle notebook's output to `~/Downloads`, then:

```bash
make finalize
```

It checks the results, updates the charts and documents, exports and publishes the model, runs the
tests, pushes and waits until the site is live. If the results look wrong, for example too many false
alarms, it stops before anything is public and suggests cutoffs from validation clips, never from
test clips. The options are explained at the top of `scripts/finalize.py`.

### Run it locally

Needs Node.js 20.9+.

```bash
cd web
npm install
npm run dev                    # http://localhost:3000
```

To try an export before publishing it:

```bash
MODEL_DIR=../build/web_model/v1 npm run dev
```

The finished site is plain files (`out/`). `npm run build && npm run preview` serves them with the
security headers of `web/vercel.json`, as visitors get them.

### Deploy the site on Vercel

1. Import this GitHub repo in Vercel and set **Root Directory** to `web`. No settings or keys are needed.
   Every push to `main` then updates the live site.
2. At launch, set `launched: true` in `web/lib/site.ts`. Until then, search engines are asked to stay
   away.

### Update the content

- **Charts:** `python -m scripts.build_site_data` writes `web/data/results.json` and the thinned-out scores
  behind the cutoff slider (`web/public/data/scores.json`) from saved evaluation results.
- **Sample clips:** `python -m scripts.publish_samples` picks and converts them. They are stored in a
  GitHub Release, like the model.
- **Name and links:** `web/lib/site.ts`.

## Local API

The website doesn't use this. `api/` offers the full Python model over HTTP on your own computer, with the
highlighted spectrogram that the browser version leaves out.

```bash
pip install -r api/requirements.txt
MOCK_MODE=1 uvicorn api.main:app --port 8000                              # made-up results
RUN_DIR=runs/main_wav2vec2_finetune uvicorn api.main:app --port 8000      # or: a trained model
```

`POST /predict` takes one form field, `file`: WAV, MP3, M4A or WebM, up to 20 seconds and 10 MB.

```bash
curl -F file=@clip.wav http://localhost:8000/predict
```

| Field | Meaning |
|---|---|
| `verdict` | `REAL`, `FAKE` or `UNSURE` |
| `leaning` | `REAL` or `FAKE`: the better guess, also when unsure |
| `score`, `threshold` | raw score, higher = more likely real; leans FAKE at or below the threshold |
| `unsure_low`, `unsure_high` | the band of scores that get `UNSURE`; empty for models without one |
| `fake_score`, `confidence` | rescaled score (0.5 = threshold), and the same in favour of the leaning; not calibrated |
| `spectrogram_png` | base64 PNG with the FAKE evidence highlighted |
| `processing_ms`, `duration_seconds`, `windows` | time taken, clip length, 4-second pieces checked |
| `model`, `mock`, `is_dummy` | run name, and whether the result is made up or from a dummy-data model |

Errors have a readable `detail`. `GET /health` reports the loaded model, and `/docs` is
interactive documentation. Audio is decoded and analysed in memory: it is never written to disk
or logged.

| Variable | Default | Meaning |
|---|---|---|
| `RUN_DIR` | `runs/main_wav2vec2_finetune` | run folder with `best.pt` |
| `MOCK_MODE` | off | `1` = made-up results |
| `ALLOWED_ORIGINS` | `http://localhost:3000`, `http://127.0.0.1:3000` | comma-separated sites allowed to call the API |
| `DEVICE` | `cpu` | `cpu`, `cuda`, `mps` or `auto` |

To run it in Docker (needs about 2 GB of memory):

```bash
python -m scripts.build_space --run runs/main_wav2vec2_finetune   # or --mock; writes build/space
docker build -t deepfake-detector-api build/space
docker run -p 8000:7860 deepfake-detector-api
```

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
- **MP3 traces in generated fakes.** LibriSpeech was made from MP3 files and the clones were not. To
  hide this, `fakes/package.py` gives the clones a similar first MP3 pass and then puts every clip
  through the same resampling and MP3 step. In a test, a simple classifier could then no longer find
  the earlier MP3 pass (52% right, 50% is guessing). Subtler differences may remain, such as the
  room noise of real recordings.
- **Chatterbox watermark.** Chatterbox puts an inaudible watermark in its output, which a detector
  could learn instead of fake speech. Its clips are for testing only: the split files say so, and
  they are never loaded for training or for choosing the cutoff. If the detector catches Chatterbox
  less often than other models, that is a fair result, not an error.
- **Few speakers.** The In-the-Wild test part has only 16 speakers. The intervals in the reports
  resample clips, not speakers, so they understate the uncertainty.
- **Simulated calls.** The codecs are real encoders, but packet loss, echo and handset
  microphones are not modelled, and the noise is synthetic pink noise rather than real rooms.
- **Explanations are approximate.** Saliency shows what the model reacted to, not proof of
  tampering.
- **Confidence is not calibrated.** The demo's percentage is a rescaled score.
- **Reproducibility.** Seeds fix the data order, crops, noise and initialisation. GPU and MPS
  kernels can still cause small differences between machines.

Deepfake Detector is a research prototype and should not be the only safeguard against fraud.

## References

- Wang et al., *ASVspoof 2019: A large-scale public database of synthesized, converted and
  replayed speech*, 2020
- Müller et al., *Does Audio Deepfake Detection Generalize?*, 2022 (In-the-Wild)
- Frank & Schönherr, *WaveFake: A Data Set to Facilitate Audio Deepfake Detection*, 2021
- Baevski et al., *wav2vec 2.0*, 2020; Babu et al., *XLS-R*, 2021
- Kinnunen et al., *t-DCF: a Detection Cost Function for the Tandem Assessment of Spoofing
  Countermeasures and Automatic Speaker Verification*, 2018
- Jung et al., *AASIST*, 2022
