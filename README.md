# Deepfake Detector

**Is this voice a person or an AI clone?** A speech deepfake detector that runs entirely in your browser,
and an honest look at where such detectors break.

[![Tests](https://github.com/VanshShrawankar/deepfake-detector/actions/workflows/ci.yml/badge.svg)](https://github.com/VanshShrawankar/deepfake-detector/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776ab)
![PyTorch](https://img.shields.io/badge/PyTorch-wav2vec%202.0-ee4c2c)
![Next.js](https://img.shields.io/badge/Next.js-static%20site-black)
![Runs in the browser](https://img.shields.io/badge/inference-in%20your%20browser-2dd4bf)

**[Try it live](https://deepfake-detector-blond.vercel.app)** ·
[Report](docs/REPORT.md) · [Indian voices and attacks](docs/TECHNICAL_REPORT.md) · [Model card](MODEL_CARD.md) · [Run it yourself](docs/DEVELOPMENT.md)

![The website's home page](docs/images/home.png)

<!-- status:start (scripts/update_docs.py) -->
> **Status:** version 2 is live. Version 3 is trained and tested, but it failed one check of the release rule, so it stays an experiment. All versions were tested on exactly the same clips.
<!-- status:end -->

> **Update, 2 January 2027:** version 3.1 was trained and tested on bigger, fairer tests. It passed six of the eight checks of its release rule, fixed before training, and failed two, so **version 2 stays live**. [The weak-spot tests](#weak-spots-and-version-31).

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
6. **A new source still breaks it.** On my [Indian Voices](#indian-voices) set, version 2 has a 29% EER and calls 56% of
   real voices fake. The languages are not the reason: real speakers of the same languages from another collection
   mostly pass.
7. **It can be fooled on purpose.** Someone with the model file can flip 82 to 83% of its correct verdicts with a change that has a
   millionth of the voice's energy, and nearly all at 40 dB. [More below](#attack-lab).
8. **Version 3 is better in most tests, and I did not release it.** It failed one check of a rule fixed before training.
   Its gain on Indian voices comes from collections it had trained on. On a Hindi collection it never saw, it is no better.
   [Why it stays an experiment](#version-3-an-experiment-not-released).
9. **On someone else's test set, every version is guessing.** On MLAAD (64 text-to-speech tools reading audiobooks),
   versions 2, 3 and 3.1 all have about 45% EER. Good results on my own tests don't carry over to a new source.
10. **Text-to-speech fakes are harder than converted voices.** On Indian voices, version 2 has 27.0% EER on
    voice-conversion fakes and 36.2% on text-to-speech; version 3.1 gets the first to 10.6% but the second only to 28.5%.
11. **Attacks are reduced, not solved.** On 500 + 500 clips, the adaptive attack flips 87% of version 2's correct fake
    verdicts. After a 2G call only 28% stay flipped, and a random input defence brings it to 20% (on a smaller sample), at the
    cost of about twice the error rate on clean In-the-Wild clips and my 2026 fakes. Version 3.1 resists fake-to-real attacks better (63%) but is easier to push
    the other way (94% of real voices made to look fake).

## Results

EER is the point where missed fakes and false alarms are equally common; lower is better. Missed fakes and
false alarms are at the one cutoff the detector really uses, which was chosen on validation clips.
All versions get exactly the same clips, and none has heard these In-the-Wild and 2026 speakers in training.
Version 2 is the live one. Version 3 is an experiment.

<!-- summary:start (scripts/update_docs.py) -->
- **ASVspoof 2019:** EER 3.2% to 3.0% (too small a change to rule out luck); version 2 is unsure about 6.0% of clips.
- **In-the-Wild:** EER 20.8% to 4.9% (better); version 2 is unsure about 5.3% of clips.
- **My 2026 fakes:** EER 48.1% to 5.6% (better); version 2 is unsure about 8.3% of clips.
<!-- summary:end -->

<!-- tests:start (scripts/update_docs.py) -->
| Test | EER: v1 / v2 / v3 | Missed fakes: v1 / v2 / v3 | False alarms: v1 / v2 / v3 | Unsure: v2 / v3 |
|---|--:|--:|--:|--:|
| ASVspoof 2019 | 3.2% / 3.0% / 1.4% | 11.7% / 6.3% / 5.7% | 0.2% / 1.0% / 0.5% | 6.0% / 6.6% |
| In-the-Wild | 20.8% / 4.9% / 5.9% | 4.2% / 7.4% / 6.9% | 56.2% / 1.6% / 3.3% | 5.3% / 11.0% |
| My 2026 fakes | 48.1% / 5.6% / 4.4% | 61.7% / 6.7% / 2.8% | 31.9% / 5.0% / 6.4% | 8.3% / 7.9% |
<!-- tests:end -->

My 2026 fakes, one cloning tool at a time, each against the same 360 real clips:

<!-- tools:start (scripts/update_docs.py) -->
| Cloning tool | Clones | EER: v1 / v2 / v3 | Missed: v1 / v2 / v3 | Unsure: v2 / v3 |
|---|--:|--:|--:|--:|
| Chatterbox (**never trained on**) | 120 | 50.8% / 3.3% / 3.3% | 73.3% / 2.5% / 0.8% | 7.5% / 3.3% |
| F5-TTS | 120 | 25.0% / 2.6% / 2.4% | 18.3% / 2.5% / 0.8% | 3.3% / 1.7% |
| Qwen3-TTS | 120 | 59.2% / 8.3% / 6.7% | 93.3% / 15.0% / 6.7% | 16.7% / 10.0% |
<!-- tools:end -->

The same ASVspoof clips, damaged on purpose:

<!-- robustness:start (scripts/update_docs.py) -->
| Test | EER: v1 / v2 / v3 | Missed fakes: v1 / v2 / v3 | False alarms: v1 / v2 / v3 | Unsure: v2 / v3 |
|---|--:|--:|--:|--:|
| Undamaged | 3.2% / 2.8% / 1.3% | 12.4% / 6.4% / 6.0% | 0.0% / 1.1% / 0.6% | 5.8% / 6.7% |
| Phone-quality sound | 3.0% / 4.3% / 2.8% | 3.2% / 10.2% / 6.9% | 2.8% / 0.7% / 0.8% | 12.4% / 3.5% |
| Landline call | 4.2% / 5.3% / 3.2% | 2.3% / 10.4% / 6.1% | 7.7% / 1.3% / 1.6% | 12.4% / 3.8% |
| 2G mobile call | 10.3% / 6.1% / 5.4% | 0.5% / 7.8% / 3.6% | 60.7% / 3.9% / 7.2% | 11.5% / 3.3% |
| Internet call | 7.7% / 5.1% / 5.0% | 0.5% / 7.9% / 4.9% | 33.1% / 2.4% / 5.1% | 10.9% / 4.0% |
| Low-quality MP3 | 14.2% / 7.4% / 5.3% | 2.4% / 14.4% / 5.7% | 59.5% / 3.4% / 5.2% | 23.4% / 7.2% |
| Light noise | 7.8% / 3.8% / 2.6% | 65.3% / 5.3% / 4.3% | 0.0% / 2.3% / 1.2% | 7.2% / 12.9% |
| Clear noise | 14.4% / 4.9% / 4.0% | 96.7% / 8.1% / 8.9% | 0.0% / 2.6% / 1.4% | 16.2% / 13.6% |
| Loud noise | 17.2% / 7.6% / 5.5% | 100.0% / 11.8% / 14.4% | 0.0% / 5.3% / 1.7% | 36.0% / 19.2% |
| Noise as loud as the voice | 22.4% / 18.1% / 10.5% | 100.0% / 24.4% / 22.2% | 0.0% / 12.9% / 5.3% | 78.5% / 30.8% |
| Scam call | 15.7% / 6.4% / 5.6% | 56.0% / 15.3% / 7.6% | 0.0% / 1.2% / 4.1% | 26.6% / 10.6% |
| Hiss | 14.8% / 6.8% / 4.4% | 100.0% / 2.0% / 4.1% | 0.0% / 17.7% / 4.7% | 8.5% / 6.8% |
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

## Indian voices

1,440 real and 1,442 fake clips in Marathi, Tamil, Telugu, Gujarati, Bengali, Hindi and Indian English, from 64 named
speakers and unnamed Hindi ones. The test part below has 630 real and 632 fake clips, from speakers no version trained on.
Version 3 did train on other speakers from most of these collections, and version 2 on none of them.
Sources, licences and known problems are in the [dataset card](docs/DATASET_CARD_INDIAN.md). The audio stays private.

<!-- indian:start (scripts/build_lab_data.py) -->
| Clips | Version | Real / fake | EER [95%] | AUC | Missed fakes | False alarms | Unsure |
|---|--:|--:|--:|--:|--:|--:|--:|
| Everything | v2 | 630 / 632 | 28.8% [23.6, 34.0] | 0.782 | 13.9% | 56.0% | 20.5% |
| Everything | v3 | 630 / 632 | 10.9% [8.2, 13.8] | 0.949 | 18.8% | 2.7% | 12.3% |
| Indian languages | v2 | 576 / 578 | 27.6% [23.4, 32.3] | 0.791 | 11.1% | 60.1% | 19.8% |
| Indian languages | v3 | 576 / 578 | 9.5% [7.3, 12.3] | 0.957 | 15.2% | 3.0% | 12.0% |
| Indian English | v2 | 54 / 54 | 24.1% | 0.831 | 44.4% | 13.0% | 27.8% |
| Indian English | v3 | 54 / 54 | 13.0% | 0.959 | 57.4% | 0.0% | 15.7% |
| Marathi | v2 | 81 / 81 | 25.9% [14.8, 28.4] | 0.863 | 0.0% | 100.0% | 3.7% |
| Marathi | v3 | 81 / 81 | 3.7% [1.2, 4.9] | 0.992 | 2.5% | 3.7% | 9.3% |
| Tamil | v2 | 108 / 108 | 17.6% [7.9, 30.1] | 0.906 | 0.0% | 51.9% | 23.1% |
| Tamil | v3 | 108 / 108 | 3.7% [0.0, 8.3] | 0.978 | 6.5% | 2.8% | 11.1% |
| Telugu | v2 | 108 / 108 | 24.1% [17.6, 29.2] | 0.840 | 2.8% | 82.4% | 19.4% |
| Telugu | v3 | 108 / 108 | 6.5% [4.2, 9.3] | 0.983 | 15.7% | 0.9% | 8.8% |
| Gujarati | v2 | 106 / 108 | 24.3% [13.2, 38.0] | 0.830 | 3.7% | 65.1% | 30.8% |
| Gujarati | v3 | 106 / 108 | 5.6% [0.5, 9.3] | 0.985 | 9.3% | 3.8% | 12.6% |
| Bengali | v2 | 54 / 54 | 16.7% | 0.915 | 0.0% | 72.2% | 21.3% |
| Bengali | v3 | 54 / 54 | 1.9% | 0.999 | 3.7% | 0.0% | 8.3% |
| Hindi | v2 | 119 / 119 | 21.8% [16.4, 27.3] | 0.840 | 47.9% | 10.1% | 17.6% |
| Hindi | v3 | 119 / 119 | 24.4% [18.9, 30.3] | 0.831 | 42.0% | 5.0% | 18.5% |
| Chatterbox | v2 | 630 / 210 | 32.4% [26.6, 39.1] | 0.728 | 19.5% | 56.0% | 22.9% |
| Chatterbox | v3 | 630 / 210 | 18.7% [13.8, 24.3] | 0.889 | 37.6% | 2.7% | 11.9% |
| kNN-VC | v2 | 630 / 211 | 25.7% [21.5, 33.2] | 0.812 | 11.4% | 56.0% | 23.7% |
| kNN-VC | v3 | 630 / 211 | 7.6% [4.1, 11.3] | 0.975 | 12.3% | 2.7% | 10.0% |
| OpenVoice V2 | v2 | 630 / 211 | 27.0% [21.4, 33.7] | 0.806 | 10.9% | 56.0% | 24.0% |
| OpenVoice V2 | v3 | 630 / 211 | 4.8% [1.8, 7.8] | 0.984 | 6.6% | 2.7% | 8.7% |
<!-- indian:end -->

**Is it the language or the recordings?** For version 2, the OpenSLR recordings are the problem. Real voices called fake, about 60 clips
per cell, with 95% intervals:

<!-- recordings:start (scripts/build_lab_data.py) -->
| Real voices called fake by v2 | FLEURS, as recorded | FLEURS, processed | OpenSLR, as recorded | OpenSLR, processed |
|---|--:|--:|--:|--:|
| Marathi | 1.7% [0.3, 8.9] | 1.7% [0.3, 8.9] | 93.3% [84.1, 97.4] | 100.0% [94.0, 100.0] |
| Tamil | 10.0% [4.7, 20.1] | 10.0% [4.7, 20.1] | 43.3% [31.6, 55.9] | 50.0% [37.7, 62.3] |
| Telugu | 11.7% [5.8, 22.2] | 1.7% [0.3, 8.9] | 55.0% [42.5, 66.9] | 80.0% [68.2, 88.2] |
| Gujarati | 0.0% [0.0, 6.0] | 0.0% [0.0, 6.0] | 43.3% [31.6, 55.9] | 66.7% [54.1, 77.3] |
| Bengali | 11.7% [5.8, 22.2] | 5.0% [1.7, 13.7] | 37.0% [25.4, 50.4] | 68.5% [55.3, 79.3] |
<!-- recordings:end -->

Version 3 accepts both kinds of recording, so it did not just swap one bias for the other:

<!-- recordings-v3:start (scripts/build_lab_data.py) -->
| Real voices called fake by v3 | FLEURS, as recorded | FLEURS, processed | OpenSLR, as recorded | OpenSLR, processed |
|---|--:|--:|--:|--:|
| Marathi | 1.7% [0.3, 8.9] | 1.7% [0.3, 8.9] | 0.0% [0.0, 6.0] | 5.0% [1.7, 13.7] |
| Tamil | 1.7% [0.3, 8.9] | 1.7% [0.3, 8.9] | 0.0% [0.0, 6.0] | 5.0% [1.7, 13.7] |
| Telugu | 6.7% [2.6, 15.9] | 5.0% [1.7, 13.7] | 0.0% [0.0, 6.0] | 0.0% [0.0, 6.0] |
| Gujarati | 0.0% [0.0, 6.0] | 0.0% [0.0, 6.0] | 3.3% [0.9, 11.4] | 8.3% [3.6, 18.1] |
| Bengali | 3.3% [0.9, 11.4] | 5.0% [1.7, 13.7] | 0.0% [0.0, 6.6] | 0.0% [0.0, 6.6] |
<!-- recordings-v3:end -->

Each language comes from one collection, so don't read the first table as a ranking of languages. Results after
phone calls, voice notes and noise are in the [technical report](docs/TECHNICAL_REPORT.md).

## Attack lab

Anyone can download the model, so I attacked it the way an expert would: change a clip very slightly, step by step, until
the verdict flips. "SNR" is how much quieter the change is than the voice: at 40 dB it has 1/10,000 of its energy.

<!-- attack:start (scripts/build_lab_data.py) -->
| Attack | Version | Direction | Clips | Fooled [95%] | Pushed to unsure | Fooled after MP3 | Fooled after Opus |
|---|--:|--:|--:|--:|--:|--:|--:|
| Standard, 60 dB | v2 | fake to real | 419 | 81.6% [77.6, 85.0] | 12.9% | 10.5% | 3.3% |
| Standard, 60 dB | v3 | fake to real | 413 | 63.4% [58.7, 67.9] | 30.0% | 4.4% | 2.7% |
| Standard, 60 dB | v2 | real to fake | 417 | 83.0% [79.1, 86.3] | 8.9% | 0.2% | 2.9% |
| Standard, 60 dB | v3 | real to fake | 450 | 52.2% [47.6, 56.8] | 33.3% | 2.2% | 4.2% |
| Standard, 50 dB | v2 | fake to real | 419 | 93.1% [90.2, 95.1] | 6.4% | 12.4% | 6.9% |
| Standard, 50 dB | v3 | fake to real | 413 | 79.2% [75.0, 82.8] | 20.1% | 4.6% | 5.3% |
| Standard, 50 dB | v2 | real to fake | 417 | 98.3% [96.6, 99.2] | 1.4% | 1.2% | 2.9% |
| Standard, 50 dB | v3 | real to fake | 450 | 72.4% [68.1, 76.4] | 27.1% | 4.0% | 5.6% |
| Standard, 40 dB | v2 | fake to real | 419 | 99.0% [97.6, 99.6] | 1.0% | 13.8% | 13.8% |
| Standard, 40 dB | v3 | fake to real | 413 | 93.9% [91.2, 95.9] | 6.1% | 6.3% | 9.0% |
| Standard, 40 dB | v2 | real to fake | 417 | 99.3% [97.9, 99.8] | 0.7% | 2.2% | 3.4% |
| Standard, 40 dB | v3 | real to fake | 450 | 90.2% [87.1, 92.6] | 9.8% | 4.4% | 8.4% |
| Standard, 30 dB | v2 | fake to real | 419 | 100.0% [99.1, 100.0] | 0.0% | 18.4% | 29.1% |
| Standard, 30 dB | v3 | fake to real | 413 | 99.5% [98.3, 99.9] | 0.5% | 10.9% | 15.7% |
| Standard, 30 dB | v2 | real to fake | 417 | 100.0% [99.1, 100.0] | 0.0% | 4.1% | 5.0% |
| Standard, 30 dB | v3 | real to fake | 450 | 95.8% [93.5, 97.3] | 4.2% | 9.6% | 10.2% |
| Stronger (EOT), 60 dB | v2 | fake to real | 26 | 76.9% [57.9, 89.0] | 15.4% | 15.4% | 3.8% |
| Stronger (EOT), 60 dB | v3 | fake to real | 26 | 42.3% [25.5, 61.1] | 50.0% | 11.5% | 0.0% |
| Stronger (EOT), 60 dB | v2 | real to fake | 30 | 53.3% [36.1, 69.8] | 26.7% | 0.0% | 3.3% |
| Stronger (EOT), 60 dB | v3 | real to fake | 31 | 25.8% [13.7, 43.2] | 48.4% | 6.5% | 12.9% |
| Stronger (EOT), 50 dB | v2 | fake to real | 26 | 96.2% [81.1, 99.3] | 3.8% | 34.6% | 23.1% |
| Stronger (EOT), 50 dB | v3 | fake to real | 26 | 69.2% [50.0, 83.5] | 30.8% | 15.4% | 3.8% |
| Stronger (EOT), 50 dB | v2 | real to fake | 30 | 93.3% [78.7, 98.2] | 3.3% | 13.3% | 10.0% |
| Stronger (EOT), 50 dB | v3 | real to fake | 31 | 51.6% [34.8, 68.0] | 48.4% | 9.7% | 19.4% |
| Stronger (EOT), 40 dB | v2 | fake to real | 26 | 96.2% [81.1, 99.3] | 3.8% | 57.7% | 57.7% |
| Stronger (EOT), 40 dB | v3 | fake to real | 26 | 92.3% [75.9, 97.9] | 7.7% | 30.8% | 30.8% |
| Stronger (EOT), 40 dB | v2 | real to fake | 30 | 100.0% [88.6, 100.0] | 0.0% | 43.3% | 33.3% |
| Stronger (EOT), 40 dB | v3 | real to fake | 31 | 77.4% [60.2, 88.6] | 22.6% | 38.7% | 22.6% |
| Stronger (EOT), 30 dB | v2 | fake to real | 26 | 100.0% [87.1, 100.0] | 0.0% | 80.8% | 84.6% |
| Stronger (EOT), 30 dB | v3 | fake to real | 26 | 96.2% [81.1, 99.3] | 3.8% | 50.0% | 61.5% |
| Stronger (EOT), 30 dB | v2 | real to fake | 30 | 100.0% [88.6, 100.0] | 0.0% | 73.3% | 60.0% |
| Stronger (EOT), 30 dB | v3 | real to fake | 31 | 93.5% [79.3, 98.2] | 6.5% | 64.5% | 64.5% |
<!-- attack:end -->

- **Without protection, version 2 falls to almost every attack,** in both directions.
- **Version 3 practised on attacks, and it helps only a little.** At 60 dB, 52 to 63% of the verdicts flip instead of 82 to 83%. At
  40 dB it is still 90 to 94%.
- **Compression only looks like protection.** After MP3 or Opus the standard attack mostly fails. An attack made for them
  still flips 33 to 58% of version 2's verdicts at 40 dB, and 23 to 39% of version 3's. MP3 alone, with no attack, already
  lets 8% of the fakes through version 2 (3% for version 3).
- **Sample size:** the standard attack ran on 500 fake and 500 real clips, and "Clips" counts those with a correct, firm verdict
  before. The stronger one is slow, so it ran on about 30 of each, and its ranges are wide.
- Whether people can hear the changes was not tested.

## Version 3: an experiment, not released

Version 3 continues from version 2, adds the Indian training speakers and practises on attacked clips. It could replace
version 2 only by passing a rule fixed before training (`eval/gate.py`). The attack rows are averages over the four loudness levels.

<!-- gate:start (scripts/build_lab_data.py) -->
| Check | v2 | v3 | Passed? |
|---|--:|--:|--:|
| EER on Indian Voices: lower | 28.8% | 10.9% | yes |
| EER on ASVspoof 2019: at most 0.5 points higher | 3.0% | 1.4% | yes |
| EER on In-the-Wild: at most 0.5 points higher | 4.9% | 5.9% | **no** |
| EER on my 2026 fakes: at most 0.5 points higher | 5.6% | 4.4% | yes |
| Standard attack, fake to real: works less often | 93.4% | 84.0% | yes |
| Standard attack, real to fake: works less often | 95.1% | 77.7% | yes |
| Stronger attack, fake to real: works less often | 92.3% | 75.0% | yes |
| Stronger attack, real to fake: works less often | 86.7% | 62.1% | yes |
<!-- gate:end -->

On In-the-Wild it is 1.0 points worse [0.5, 1.5], twice what the rule allows. I did not change the rule afterwards, so version 2
stays live.

**Did it learn Indian voices, or these recordings?** Mostly the recordings:

<!-- sources:start (scripts/build_lab_data.py) -->
| Recordings from | In v3's training? | Fakes | Real / fake | EER v2 | EER v3 | Missed v2 | Missed v3 | False alarms v2 | False alarms v3 |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| OpenSLR (five languages) | other speakers | all | 457 / 459 | 24.2% | 5.5% | 1.5% | 8.3% | 73.1% | 2.4% |
| OpenSLR (five languages) | other speakers | Chatterbox only | 457 / 153 | 26.9% | 9.3% | 0.7% | 21.6% | 73.1% | 2.4% |
| CMU ARCTIC (Indian English) | other speakers | all | 54 / 54 | 24.1% | 13.0% | 44.4% | 57.4% | 13.0% | 0.0% |
| CMU ARCTIC (Indian English) | other speakers | Chatterbox only | 54 / 18 | 23.1% | 17.6% | 44.4% | 66.7% | 13.0% | 0.0% |
| FLEURS (Hindi) | **never** | all | 119 / 119 | 21.8% | 24.4% | 47.9% | 42.0% | 10.1% | 5.0% |
| FLEURS (Hindi) | **never** | Chatterbox only | 119 / 39 | 38.6% | 41.5% | 82.1% | 87.2% | 10.1% | 5.0% |
<!-- sources:end -->

- **Where it had trained on other speakers from the same collection,** the EER falls. **On Hindi from FLEURS, which it never saw,
  it does not.**
- **It misses more Chatterbox clones on the Indian set:** 38% instead of 20%. No version trained on that tool.
- **It misses 57% of the Indian English fakes.** That test has only two speakers, so take it as a warning, not a measurement.

## Weak spots and version 3.1

Four weak spots were measured again on 1 and 2 January 2027, and version 3.1 was trained to fix them. Its release
rule, [RELEASE_RULE_V3_1.md](RELEASE_RULE_V3_1.md), was committed before any new score existed and was not changed.

1. **Small test sets.** Indian English went from 2 to 36 test speakers, the attack from about 166 clips to 500 real
   and 500 fake, and four outside benchmarks were added that no version trained on. In-the-Wild's held-out speakers
   can't grow (versions 2 and 3 used 38 of its 54 for training or the cutoff), so those results rely on speaker-level ranges.
2. **Unseen recordings.** FLEURS is held out completely (the leave-one-collection-out test).
3. **Voice conversion only.** The second Indian set adds text-to-speech fakes from XTTS-v2, MMS-TTS, Chatterbox and
   Piper; Chatterbox and Piper are never trained on.
4. **Attacks.** An adaptive attack that plans for MP3, Opus and noise, then sent on through phone channels, plus a
   random input defence attacked through its own randomness.

### All versions

<!-- final-table:start (scripts/weakspots_docs.py) -->
| Test (EER unless said, 95% range) | Real / fake | v1 | v2 (live) | v3 | v3.1 |
|---|---|---|---|---|---|
| ASVspoof 2019 LA eval | 7,355 / 63,882 | 3.2% [2.9, 3.4] | 3.0% [2.7, 3.2] | 1.4% [1.2, 1.6] | 1.7% [1.5, 1.9] |
| In-the-Wild, 16 held-out speakers | 6,618 / 2,408 | 20.8% [19.8, 22.0] | 4.9% [4.4, 5.4] | 5.9% [5.2, 6.6] | 4.0% [3.5, 4.7] |
| My 2026 fakes (8 speakers) | 360 / 360 | 48.1% [44.2, 51.4] | 5.6% [4.2, 7.5] | 4.4% [2.9, 5.8] | 4.2% [3.1, 6.4] |
| Chatterbox only, never trained on | 360 / 120 | 50.8% [45.8, 54.9] | 3.3% [1.7, 5.8] | 3.3% [1.4, 5.0] | 3.3% [0.8, 5.0] |
| Indian voices, both sets (63 speakers) | 1,180 / 1,419 | not tested | 30.1% [27.3, 33.1] | 19.9% [18.1, 21.9] | 18.1% [16.2, 20.1] |
| FLEURS, never trained on (7 languages) | 479 / 278 | not tested | 21.9% [18.8, 24.9] | 21.9% [18.6, 25.6] | 19.0% [16.1, 22.3] |
| MLAAD English (64 tools) | 6,070 / 6,400 | not tested | 44.8% [38.4, 54.7] | 45.5% [38.8, 56.0] | 45.6% [39.2, 54.4] |
| Commercial voices (6 services) | 933 / 933 | not tested | 17.3% [11.1, 23.8] | 25.0% [16.8, 35.6] | 22.8% [16.0, 29.8] |
| Indian lecturers, real only: called fake | 331 / 0 | not tested | 7.3% [4.9, 10.6] | 11.5% [8.5, 15.4] | 52.3% [46.9, 57.6] |
| Adaptive attack: fake passes as real | 500 / 500 chosen | not tested | 87.0% | 45.3% (60-40 dB) | 62.7% |
| Adaptive attack: real looks fake | 500 / 500 chosen | not tested | 82.9% | 35.9% (60-40 dB) | 94.2% |

EER is the error rate where missed fakes and false alarms are equal; lower is better, 50% is guessing. Ranges redraw whole speakers (FLEURS and MLAAD: see the notes below). Attack rows: share of correctly judged clips whose verdict flipped, averaged over 60, 50, 40 and 30 dB.
<!-- final-table:end -->

### The release rule for version 3.1

<!-- v31-gate:start (scripts/weakspots_docs.py) -->
| Check (RELEASE_RULE_V3_1.md) | v2 | v3.1 | Result |
|---|---|---|---|
| a1 Indian Voices overall: lower EER | 30.09% | 18.12% | passed |
| a2 FLEURS, the held-out collection: lower EER | 21.93% | 19.03% | passed |
| b1 Adaptive attack, fake to real: succeeds less often | 86.99% | 62.73% | passed |
| b2 Adaptive attack, real to fake: succeeds less often | 82.91% | 94.21% | **failed** |
| c1 asvspoof2019_la_eval: at most 0.5 EER points worse | 2.95% | 1.71% | passed |
| c2 in_the_wild_test: at most 0.5 EER points worse | 4.85% | 3.99% | passed |
| c3 generated_fakes_test: at most 0.5 EER points worse | 5.56% | 4.17% | passed |
| c4 MLAAD-tiny English: at most 0.5 EER points worse | 44.84% | 45.58% | **failed** |

Version 3.1 fails two of eight checks, so version 2 stays live. The rule was fixed before v3.1 was trained and was not changed.
<!-- v31-gate:end -->

Why it failed: version 3.1's cutoff, chosen to miss at most 2% of fakes on validation clips, sits much higher than
version 2's. It misses fewer fakes but calls many more real voices fake (17.7% on In-the-Wild against 1.6%), and a
real voice needs a smaller push to cross it. On MLAAD both versions are near guessing, and 3.1 is 0.7 points worse.

### Indian voices, both sets

<!-- weak-indian:start (scripts/weakspots_docs.py) -->
| Indian test clips | Speakers | Real / fake | v2: EER; missed / false alarms | v3 | v3.1 |
|---|---|---|---|---|---|
| Both sets | 63 | 1,180 / 1,419 | 30.1% [27.3, 33.1]; 28.1% / 33.8% | 19.9% [18.1, 21.9]; 33.3% / 3.7% | 18.1% [16.2, 20.1]; 8.8% / 45.2% |
| Indian English | 36 | 244 / 422 | 29.1% [20.6, 35.8]; 58.5% / 11.1% | 23.0% [18.8, 29.4]; 46.2% / 6.6% | 19.7% [16.1, 23.9]; 13.5% / 28.3% |
| Indian languages | 27 | 936 / 997 | 26.7% [22.7, 29.6]; 15.2% / 39.7% | 17.8% [15.9, 19.8]; 27.9% / 3.0% | 16.2% [14.4, 18.8]; 6.8% / 49.6% |
| Voice-conversion fakes | 60 | 1,180 / 879 | 27.0% [24.0, 29.8]; 21.5% / 33.8% | 12.3% [9.9, 15.0]; 18.8% / 3.7% | 10.6% [8.1, 13.1]; 2.8% / 45.2% |
| Text-to-speech fakes | 63 | 1,180 / 540 | 36.1% [31.4, 40.0]; 38.9% / 33.8% | 30.0% [26.1, 34.0]; 57.0% / 3.7% | 28.5% [24.7, 33.3]; 18.5% / 45.2% |
| FLEURS (held out) | 7 | 479 / 278 | 21.9% [18.8, 24.9]; 43.2% / 7.9% | 21.9% [18.6, 25.6]; 35.3% / 3.5% | 19.0% [16.1, 22.3]; 6.5% / 65.3% |
| Speech Accent Archive | 30 | 90 / 240 | 34.5% [27.6, 43.3]; 55.0% / 22.2% | 31.2% [26.7, 36.5]; 42.9% / 16.7% | 25.5% [19.4, 29.2]; 12.1% / 51.1% |
| L2-ARCTIC (test only) | 4 | 100 / 128 | 22.8% [17.1, 31.6]; 71.1% / 0.0% | 18.9% [15.7, 23.2]; 47.7% / 1.0% | 17.1% [11.0, 22.4]; 14.1% / 21.0% |
| Chatterbox (never trained on) | 60 | 1,180 / 302 | 32.1% [27.3, 35.8]; 31.5% / 33.8% | 23.2% [18.7, 28.3]; 42.1% / 3.7% | 21.2% [16.9, 26.4]; 11.9% / 45.2% |
| Piper (never trained on) | 60 | 1,180 / 136 | 16.3% [11.0, 21.7]; 3.7% / 33.8% | 36.8% [30.9, 44.4]; 77.9% / 3.7% | 40.3% [33.5, 47.8]; 33.8% / 45.2% |
| XTTS-v2 | 60 | 1,180 / 165 | 43.5% [37.6, 48.3]; 58.8% / 33.8% | 26.6% [22.2, 32.4]; 52.7% / 3.7% | 21.2% [16.7, 26.1]; 12.1% / 45.2% |
| MMS-TTS | 63 | 1,180 / 90 | 24.6% [16.6, 36.4]; 15.6% / 33.8% | 12.2% [9.0, 14.6]; 23.3% / 3.7% | 9.0% [4.0, 13.3]; 0.0% / 45.2% |

A tool's row compares its fakes with every real clip. FLEURS names no speakers: its 7 'speakers' are languages, and its ranges treat each clip alone, so they are too narrow.
<!-- weak-indian:end -->

### Outside benchmarks

<!-- weak-outside:start (scripts/weakspots_docs.py) -->
| Outside benchmark | Real / fake | v2: EER; missed / false alarms | v3 | v3.1 |
|---|---|---|---|---|
| MLAAD English, all 64 tools | 6,070 / 6,400 | 44.8% [38.4, 54.7]; 56.8% / 33.0% | 45.5% [38.8, 56.0]; 57.7% / 34.4% | 45.6% [39.2, 54.4]; 29.7% / 61.4% |
| MLAAD English, tools no version trained on | 6,070 / 6,000 | 45.1% [38.7, 54.4]; 57.2% / 33.0% | 46.2% [39.4, 55.3]; 58.8% / 34.4% | 46.2% [39.8, 54.3]; 30.9% / 61.4% |
| MLAAD German | 1,320 / 1,500 | 46.2% [37.0, 54.9]; 41.4% / 52.3% | 47.0% [40.3, 53.0]; 54.1% / 37.6% | 46.5% [39.6, 52.8]; 11.5% / 88.5% |
| Commercial voices | 933 / 933 | 17.3% [11.1, 23.8]; 38.2% / 4.0% | 25.0% [16.8, 35.6]; 36.8% / 5.1% | 22.8% [16.0, 29.8]; 20.5% / 26.5% |

MLAAD's real clips come from few audiobook readers (M-AILABS), so its ranges are wide. None of these clips was used for training or for a cutoff.
<!-- weak-outside:end -->

### Attacks: reduced, not solved

<!-- weak-attack:start (scripts/weakspots_docs.py) -->
| Attacked clip arrives | Fake to real: v2 | v3 | v3.1 | Real to fake: v2 | v3 | v3.1 |
|---|---|---|---|---|---|---|
| As the attacker made it | 87.0% | 45.3% | 62.7% | 82.9% | 35.9% | 94.2% |
| After MP3 | 40.4% | 13.6% | 9.8% | 19.7% | 15.2% | 72.0% |
| After Opus (voice note) | 38.2% | 15.3% | 10.7% | 15.6% | 12.3% | 55.1% |
| After GSM (2G call) | 27.5% | 7.9% | 7.3% | 16.5% | 10.7% | 52.1% |
| After G.711 (landline) | 53.0% | 23.9% | 27.4% | 22.9% | 9.3% | 46.1% |
| Through the input defence (v2, 112 + 78 clips) | 19.9% |  |  | 26.6% |  |  |

Out of 500 fake and 500 real clips, counting those each version judged right first (v2 (live) 419 fakes and 417 real, v3 413 fakes and 450 real, v3.1 483 fakes and 397 real). Averaged over 60, 50, 40 and 30 dB; v3 over 60, 50 and 40 dB only, as its 30 dB run ran out of time. The attack uses a faster schedule (one transform per step, with momentum), which was slightly weaker than the full attack in a check on 24 clips.
<!-- weak-attack:end -->

The input defence, on 500 + 500 clean clips per test set:

<!-- weak-defence:start (scripts/weakspots_docs.py) -->
| v2 on clean audio | Real / fake | EER plain | EER defended | False alarms plain | defended |
|---|---|---|---|---|---|
| in the wild test | 500 / 500 | 5.2% | 11.0% | 1.2% | 4.0% |
| generated fakes test | 360 / 360 | 5.6% | 10.6% | 5.0% | 19.2% |
| asvspoof2019 la eval | 500 / 500 | 3.0% | 4.4% | 1.6% | 13.0% |
| indian voices test | 500 / 500 | 29.0% | 30.0% | 55.2% | 76.8% |
<!-- weak-defence:end -->

It blocks most quiet attacks, but doubles the error rate on two of four tests, so the website doesn't use it.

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
| 6 | `make_indian_voices_kaggle.ipynb` | build the Indian Voices set |
| 7 | `attack_and_indian_test_kaggle.ipynb` | test version 2 on it, and attack version 2 |
| 8 | `train_v3_kaggle.ipynb` | train version 3, compare it, attack it and apply the rule |

Steps 6 to 8 can also be started from a terminal with `python -m scripts.kaggle_run`.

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
- **Not robust to attacks.** Someone with the model can change a clip so that the verdict flips.
- **Unreliable on some recordings,** such as the OpenSLR ones, where the live version 2 calls most real voices fake.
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
| [OpenSLR 37, 64, 65, 66, 78](https://www.openslr.org/resources.php) | real Indian voices | CC BY-SA 4.0 |
| [FLEURS](https://huggingface.co/datasets/google/fleurs) | real Hindi voices, checks | CC BY 4.0 |
| [CMU ARCTIC](http://festvox.org/cmu_arctic/) | real Indian English voices | free for any use |
| [MMS-TTS](https://huggingface.co/facebook/mms-tts-hin) | reads sentences for the Indian clones | CC BY-NC 4.0, **non-commercial** |
| [kNN-VC](https://github.com/bshall/knn-vc), [OpenVoice V2](https://github.com/myshell-ai/OpenVoice) | Indian clones | MIT |

The code in this repository is under the [MIT licence](LICENSE). The published models are not: they are for
non-commercial use only (CC BY-NC 4.0). Only speakers of these public
research datasets were cloned, reading neutral sentences. Datasets and model weights are not in this repository.

## References

- Wang et al., *ASVspoof 2019: A large-scale public database of synthesized, converted and
  replayed speech*, 2020
- Müller et al., *Does Audio Deepfake Detection Generalize?*, 2022 (In-the-Wild)
- Frank & Schönherr, *WaveFake: A Data Set to Facilitate Audio Deepfake Detection*, 2021
- Baevski et al., *wav2vec 2.0*, 2020; Babu et al., *XLS-R*, 2021
- Kinnunen et al., *t-DCF: a Detection Cost Function for the Tandem Assessment of Spoofing
  Countermeasures and Automatic Speaker Verification*, 2018
- Jung et al., *AASIST*, 2022
- Madry et al., *Towards Deep Learning Models Resistant to Adversarial Attacks*, 2018
