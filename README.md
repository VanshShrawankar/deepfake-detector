# Deepfake Detector

**Is this voice a person or an AI clone?** A speech deepfake detector that runs entirely in your browser,
and an honest look at where such detectors break.

[![Tests](https://github.com/VanshShrawankar/deepfake-detector/actions/workflows/ci.yml/badge.svg)](https://github.com/VanshShrawankar/deepfake-detector/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776ab)
![PyTorch](https://img.shields.io/badge/PyTorch-wav2vec%202.0-ee4c2c)
![Next.js](https://img.shields.io/badge/Next.js-static%20site-black)
![Runs in the browser](https://img.shields.io/badge/inference-in%20your%20browser-2dd4bf)

**[Try it live](https://deepfake-detector-blond.vercel.app)** ·
[Report](docs/REPORT.md) · [Model card](MODEL_CARD.md) · [Run it yourself](docs/DEVELOPMENT.md)

![The website's home page](docs/images/home.png)

<!-- status:start (scripts/update_docs.py) -->
> **Status:** version 2 is trained and live. Both versions were tested on exactly the same clips.
<!-- status:end -->

## What it does

- **Checks a clip second by second.** Drop in a file or record your voice, and get REAL, FAKE or UNSURE
  with a timeline of the whole clip.
- **Keeps your audio private.** The model runs on your device (WebGPU, or WebAssembly). Nothing is
  uploaded, and there are no analytics.
- **Shows its own weaknesses.** You can move the decision cutoff over the real test scores, and see what a
  phone line or background noise does to the error rates.

| A clip that is half real, half fake | Moving the cutoff on In-the-Wild |
|---|---|
| ![Result card with a timeline](docs/images/result.png) | ![Cutoff explorer](docs/images/cutoff.png) |

## Key findings

1. **A great benchmark score says little about the real world.** Version 1 has a 3.15% equal error rate (EER)
   on ASVspoof 2019, 23.5% on clips from the internet, and 48.1% on voices I cloned with 2026 tools, where
   50% is guessing.
2. **Compression makes real people sound fake.** After a 2G call, version 1 calls 61% of real voices fake.
3. **Noise hides the fakes.** With light background noise it misses 65% of them; with loud noise, nearly
   all.
4. **Not all cloning tools are alike.** It caught 82% of F5-TTS clones, 27% of Chatterbox and only 7% of
   Qwen3-TTS.

5. **Training on those failures fixes most of them.** Version 2 trains on damaged audio, internet clips and modern
   clones, with speakers kept strictly apart, and may answer "unsure". The EER falls from 20.8% to 4.9% on held-out
   In-the-Wild speakers and from 48.1% to 5.6% on my 2026 fakes. On Chatterbox, a tool it never trained on, it
   falls from 50.8% to 3.3%. False alarms after a 2G call fall from 61% to 4%.
6. **It isn't solved.** Version 2 still misses 6 to 7% of fakes, is slightly worse on clean phone sound, and hasn't
   been tested on a truly new source. [More below](#read-these-numbers-with-care).

## Results

EER is the point where missed fakes and false alarms are equally common; lower is better. Missed fakes and
false alarms are at the one cutoff the detector really uses, which was chosen on validation clips.
Both versions get exactly the same clips, and neither has heard these In-the-Wild and 2026 speakers in training.

<!-- summary:start (scripts/update_docs.py) -->
- **ASVspoof 2019:** EER 3.2% to 3.0% (too small a change to rule out luck); version 2 is unsure about 6.0% of clips.
- **In-the-Wild:** EER 20.8% to 4.9% (better); version 2 is unsure about 5.3% of clips.
- **My 2026 fakes:** EER 48.1% to 5.6% (better); version 2 is unsure about 8.3% of clips.
<!-- summary:end -->

<!-- tests:start (scripts/update_docs.py) -->
| Test | EER v1 | EER v2 | Missed fakes v1 | Missed fakes v2 | False alarms v1 | False alarms v2 | Unsure v2 |
|---|--:|--:|--:|--:|--:|--:|--:|
| ASVspoof 2019 | 3.2% | 3.0% | 11.7% | 6.3% | 0.2% | 1.0% | 6.0% |
| In-the-Wild | 20.8% | 4.9% | 4.2% | 7.4% | 56.2% | 1.6% | 5.3% |
| My 2026 fakes | 48.1% | 5.6% | 61.7% | 6.7% | 31.9% | 5.0% | 8.3% |
<!-- tests:end -->

My 2026 fakes, one cloning tool at a time, each against the same 360 real clips:

<!-- tools:start (scripts/update_docs.py) -->
| Cloning tool | Clones | EER v1 | EER v2 [95% interval] | Missed v1 | Missed v2 | Unsure v2 |
|---|--:|--:|--:|--:|--:|--:|
| Chatterbox (**never trained on**) | 120 | 50.8% | 3.3% [1.7, 5.8] | 73.3% | 2.5% | 7.5% |
| F5-TTS | 120 | 25.0% | 2.6% [1.5, 5.3] | 18.3% | 2.5% | 3.3% |
| Qwen3-TTS | 120 | 59.2% | 8.3% [5.8, 11.7] | 93.3% | 15.0% | 16.7% |
<!-- tools:end -->

The same ASVspoof clips, damaged on purpose:

<!-- robustness:start (scripts/update_docs.py) -->
| Test | EER v1 | EER v2 | Missed fakes v1 | Missed fakes v2 | False alarms v1 | False alarms v2 | Unsure v2 |
|---|--:|--:|--:|--:|--:|--:|--:|
| Undamaged | 3.2% | 2.8% | 12.4% | 6.4% | 0.0% | 1.1% | 5.8% |
| Phone-quality sound | 3.0% | 4.3% | 3.2% | 10.2% | 2.8% | 0.7% | 12.4% |
| Landline call | 4.2% | 5.3% | 2.3% | 10.4% | 7.7% | 1.3% | 12.4% |
| 2G mobile call | 10.3% | 6.1% | 0.5% | 7.8% | 60.7% | 3.9% | 11.5% |
| Internet call | 7.7% | 5.1% | 0.5% | 7.9% | 33.1% | 2.4% | 10.9% |
| Low-quality MP3 | 14.2% | 7.4% | 2.4% | 14.4% | 59.5% | 3.4% | 23.4% |
| Light noise | 7.8% | 3.8% | 65.3% | 5.3% | 0.0% | 2.3% | 7.2% |
| Clear noise | 14.4% | 4.9% | 96.7% | 8.1% | 0.0% | 2.6% | 16.2% |
| Loud noise | 17.2% | 7.6% | 100.0% | 11.8% | 0.0% | 5.3% | 36.0% |
| Noise as loud as the voice | 22.4% | 18.1% | 100.0% | 24.4% | 0.0% | 12.9% | 78.5% |
| Scam call | 15.7% | 6.4% | 56.0% | 15.3% | 0.0% | 1.2% | 26.6% |
| Hiss | 14.8% | 6.8% | 100.0% | 2.0% | 0.0% | 17.7% | 8.5% |
<!-- robustness:end -->

The In-the-Wild row covers the 16 speakers held out for this comparison. On all 54 speakers, version 1's
EER is 23.5%. Confidence intervals and more tables are in the [report](docs/REPORT.md).

### Read these numbers with care

<!-- caveats:start (scripts/update_docs.py) -->
- **In-the-Wild is no longer a new source for version 2.** It trained on 33 other speakers from the same collection. The test speakers were held out, but the recordings come from the same source, so expect worse results on audio from somewhere else. Version 1 never saw any of it.
- **The In-the-Wild test has only 16 speakers.** The 95% intervals cover the luck of which clips were tested, not which speakers.
- **My 2026 fakes were all made the same way,** in training and in the test. Only the speakers are new, and for Chatterbox also the cloning tool.
- **About one point worse on clean phone sound.** The EER went from 3.0% to 4.3% with plain 8 kHz sound, and from 4.2% to 5.3% after a landline call (G.711).
- **Noise as loud as the voice (0 dB) is still hard.** EER 22.4% to 18.1%, and version 2 is unsure about 78.5% of those clips.
- **The 2% goal for missed fakes was not met on the tests.** The cutoff misses under 2% on validation clips, but 6 to 7% on the three test sets. I did not move it afterwards, because that would be tuning on test data.
<!-- caveats:end -->

## How it works

```mermaid
flowchart LR
    A["Voice clip<br/>16 kHz, 4 s windows"] --> B["wav2vec 2.0<br/>12 layers, top 4 fine-tuned"]
    B --> C["Learned mix<br/>of all layers"]
    C --> D["Mean + spread<br/>over time"]
    D --> E["Small classifier"]
    E --> F{"Score vs cutoff"}
    F -->|above| G["REAL"]
    F -->|close| H["UNSURE"]
    F -->|below| I["FAKE"]
```

```mermaid
flowchart LR
    K["Kaggle notebooks<br/>train and test"] --> X["make finalize<br/>check, export to int8 ONNX"]
    X --> R["GitHub Release<br/>stores the model"]
    R --> V["Vercel build<br/>static site"]
    V --> W["Your browser<br/>runs the model"]
```

## Reproduce it

Everything runs on free tiers. The notebooks are in [`notebooks/`](notebooks), and each explains its setup at
the top.

| Step | Where | What |
|---|---|---|
| 1 | `train_deepfake_detector_kaggle.ipynb` | train version 1 on ASVspoof 2019 |
| 2 | `test_kaggle.ipynb` | test it on In-the-Wild and on damaged audio |
| 3 | `make_fakes_kaggle.ipynb` | clone LibriSpeech voices with three current tools |
| 4 | `train_v2_kaggle.ipynb` | train version 2, then compare both on the same clips |
| 5 | `make finalize`, on your computer | check, export, publish and update the site |

To see that the code works without downloading any data:

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
bash scripts/run_dummy.sh      # tiny made-up data, every step
python -m pytest
```

[docs/DEVELOPMENT.md](docs/DEVELOPMENT.md) covers local training, the options, the website and the API.

## Limitations

- **It is not proof.** Never use a result as the only evidence that a recording is real or fake.
- **It ages.** New cloning tools appear all the time. Like antivirus software, it has to be retrained.
- **Benchmark shortcuts.** ASVspoof 2019 LA is known to have cues unrelated to synthesis, such
  as differing silence lengths. A low in-domain EER is weak evidence by itself.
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

## Data, models and licences

| What | Used for | Licence |
|---|---|---|
| [ASVspoof 2019 LA](https://datashare.ed.ac.uk/handle/10283/3336) | training, testing | ODC-By |
| [In-the-Wild](https://deepfake-total.com/in_the_wild) | testing; part of version 2's training | see its page |
| [LibriSpeech](https://www.openslr.org/12/) | real voices to clone | CC BY 4.0 |
| [wav2vec2-base](https://huggingface.co/facebook/wav2vec2-base) | pretrained speech model | Apache 2.0 |
| [Chatterbox](https://huggingface.co/ResembleAI/chatterbox) | cloned voices, testing only | MIT |
| [F5-TTS](https://huggingface.co/SWivid/F5-TTS) | cloned voices | weights CC BY-NC 4.0, **non-commercial** |
| [Qwen3-TTS](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-Base) | cloned voices | Apache 2.0 |

The code in this repository is under the [MIT licence](LICENSE). The published models are not: they are for
non-commercial use only (CC BY-NC 4.0). Only LibriSpeech speakers were cloned,
reading neutral sentences. Datasets and model weights are not in this repository.

## References

- Wang et al., *ASVspoof 2019: A large-scale public database of synthesized, converted and
  replayed speech*, 2020
- Müller et al., *Does Audio Deepfake Detection Generalize?*, 2022 (In-the-Wild)
- Frank & Schönherr, *WaveFake: A Data Set to Facilitate Audio Deepfake Detection*, 2021
- Baevski et al., *wav2vec 2.0*, 2020; Babu et al., *XLS-R*, 2021
- Kinnunen et al., *t-DCF: a Detection Cost Function for the Tandem Assessment of Spoofing
  Countermeasures and Automatic Speaker Verification*, 2018
- Jung et al., *AASIST*, 2022
