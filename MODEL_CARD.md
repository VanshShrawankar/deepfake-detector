# Deepfake Detector, version 2

Listens to a short voice clip and scores whether it sounds like a **real person** or a
**computer-made (synthesised or cloned) voice**. It is small enough to run inside a web browser, so the
audio never has to leave the device. A student research project;
[the code is on GitHub](https://github.com/VanshShrawankar/deepfake-detector).

> **Never use it as proof that audio is real,** and don't use it as proof that audio is fake either. A
> verdict only means that this model did or didn't find traces it knows.

## Intended use

- Research, teaching and demonstrations of audio deepfake detection.
- One weak hint among others, alongside checks such as ringing back on a number you know.

**Not for** evidence in court or in a dispute, accusing or clearing someone, automatic blocking, identity
checks, or any decision about a person without human judgement.

## Model and training data

[wav2vec2-base](https://huggingface.co/facebook/wav2vec2-base) with its top 4 of 12 layers fine-tuned, a
learned mix of all layers, and a small classifier. Compared with version 1:

- It also trained on part of [In-the-Wild](https://deepfake-total.com/in_the_wild) and on LibriSpeech
  voices cloned with F5-TTS and Qwen3-TTS, next to
  [ASVspoof 2019](https://www.asvspoof.org/index2019.html) logical access. The split is by speaker:
  nobody in the tests below was heard in training. Chatterbox clones were kept for testing only.
- Half of the training clips, real and fake alike, were damaged with noise, phone and internet codecs,
  MP3 or a low sample rate.
- Its cutoff was chosen on validation clips, and scores close to it are reported as "unsure".

## Results

Both versions on exactly the same clips. Missed fakes and false alarms count every clip by the side it
leans to.

| Test | EER v1 | EER v2 | Missed fakes v1 | Missed fakes v2 | False alarms v1 | False alarms v2 | Unsure v2 |
|---|--:|--:|--:|--:|--:|--:|--:|
| ASVspoof 2019 | 3.2% | 3.0% | 11.7% | 6.3% | 0.2% | 1.0% | 6.0% |
| In-the-Wild | 20.8% | 4.9% | 4.2% | 7.4% | 56.2% | 1.6% | 5.3% |
| My 2026 fakes | 48.1% | 5.6% | 61.7% | 6.7% | 31.9% | 5.0% | 8.3% |

**One cloning tool at a time** (my 2026 fakes, against the same 360 real clips)

| Cloning tool | Clones | EER v1 | EER v2 [95% interval] | Missed v1 | Missed v2 | Unsure v2 |
|---|--:|--:|--:|--:|--:|--:|
| Chatterbox (**never trained on**) | 120 | 50.8% | 3.3% [1.7, 5.8] | 73.3% | 2.5% | 7.5% |
| F5-TTS | 120 | 25.0% | 2.6% [1.5, 5.3] | 18.3% | 2.5% | 3.3% |
| Qwen3-TTS | 120 | 59.2% | 8.3% [5.8, 11.7] | 93.3% | 15.0% | 16.7% |

**ASVspoof eval clips, damaged on purpose**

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

Version 2 practised on similar damage, which flatters it here. "Hiss" (white noise) was left out of its
training as a fairer check.

## Read these numbers with care

- **In-the-Wild is no longer a new source for version 2.** It trained on 33 other speakers from the same collection. The test speakers were held out, but the recordings come from the same source, so expect worse results on audio from somewhere else. Version 1 never saw any of it.
- **The In-the-Wild test has only 16 speakers.** The 95% intervals cover the luck of which clips were tested, not which speakers.
- **My 2026 fakes were all made the same way,** in training and in the test. Only the speakers are new, and for Chatterbox also the cloning tool.
- **About one point worse on clean phone sound.** The EER went from 3.0% to 4.3% with plain 8 kHz sound, and from 4.2% to 5.3% after a landline call (G.711).
- **Noise as loud as the voice (0 dB) is still hard.** EER 22.4% to 18.1%, and version 2 is unsure about 78.5% of those clips.
- **The 2% goal for missed fakes was not met on the tests.** The cutoff misses under 2% on validation clips, but 6 to 7% on the three test sets. I did not move it afterwards, because that would be tuning on test data.

## Later tests (January 2027)

Four outside benchmarks that no version trained on, and a larger attack, measured after release. This file is
unchanged; version 3.1 is shown for comparison and was not released (it failed its release rule).

<!-- weak-outside:start (scripts/weakspots_docs.py) -->
| Outside benchmark | Real / fake | v2: EER; missed / false alarms | v3 | v3.1 |
|---|---|---|---|---|
| MLAAD English, all 64 tools | 6,070 / 6,400 | 44.8% [38.4, 54.7]; 56.8% / 33.0% | 45.5% [38.8, 56.0]; 57.7% / 34.4% | 45.6% [39.2, 54.4]; 29.7% / 61.4% |
| MLAAD English, tools no version trained on | 6,070 / 6,000 | 45.1% [38.7, 54.4]; 57.2% / 33.0% | 46.2% [39.4, 55.3]; 58.8% / 34.4% | 46.2% [39.8, 54.3]; 30.9% / 61.4% |
| MLAAD German | 1,320 / 1,500 | 46.2% [37.0, 54.9]; 41.4% / 52.3% | 47.0% [40.3, 53.0]; 54.1% / 37.6% | 46.5% [39.6, 52.8]; 11.5% / 88.5% |
| Commercial voices | 933 / 933 | 17.3% [11.1, 23.8]; 38.2% / 4.0% | 25.0% [16.8, 35.6]; 36.8% / 5.1% | 22.8% [16.0, 29.8]; 20.5% / 26.5% |

MLAAD's real clips come from few audiobook readers (M-AILABS), so its ranges are wide. None of these clips was used for training or for a cutoff.
<!-- weak-outside:end -->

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

## Limitations

- **Near chance on an outside benchmark.** On MLAAD (64 text-to-speech tools, 6,070 real and 6,400 fake clips) its
  EER is 44.8%. Do not rely on it for audio unlike its training data.
- **New voice-cloning tools appear all the time.** Expect it to miss more fakes from tools it hasn't
  trained on.
- **The set of 2026 fakes is small:** 24 test speakers and three cloning tools.
- **Unreliable on some new sources.** On a set of Indian voices (630 real and 632 fake test clips) it has a 29% EER and
  calls 56% of real voices fake. The cause is the kind of recording, not the language: real speakers of the same
  languages from another collection mostly pass.
- **It can be fooled on purpose.** Someone with this file can add a computed change with 1/10,000 of the voice's energy
  (40 dB) and flip nearly every correct verdict, in both directions (419 fake and 417 real clips). An attack made for
  compression still flips 33 to 58% after MP3 or Opus (26 and 30 clips).
- **There is a version 3, and it was not released.** It is better on Indian voices and slightly harder to attack, but one
  point worse on In-the-Wild, which broke a rule fixed before training. See the technical report.
- **Children's voices and singing** are untested.
- **Benchmark shortcuts.** ASVspoof 2019 is known to have cues unrelated to synthesis, such as the
  length of silences.
- **The confidence shown is not a probability.** It is a rescaled score.

## This file

`model.int8.onnx` (135 MB, int8 ONNX) is the version the website uses. It was compared with the original
PyTorch model on a fixed sample, half real and half fake, using the first 4 seconds of each clip. This
only checks that the smaller file behaves the same: version 2 trained on some of these In-the-Wild speakers.

| Checked on | Clips | EER, original | EER, this file | Same verdict |
|---|---|---|---|---|
| ASVspoof 2019 LA eval | 1,000 | 2.60% | 2.60% | 100.0% |
| In-the-Wild | 1,000 | 1.20% | 1.20% | 99.6% |

**Input** `audio`: float32, shape (1, 64600), one window of 16 kHz mono audio. Shorter clips are repeated to
fill it. Loudness is normalised inside the model. **Output** `score`: higher means more likely real. At or
below -3.6664 it leans fake. For longer clips, average the scores of the windows. `model.json` holds
these settings and the "unsure" band.

## Licence

CC BY-NC 4.0: free for non-commercial use, with credit. wav2vec2-base is Apache 2.0, ASVspoof 2019 is
available under ODC-By, LibriSpeech is CC BY 4.0, and some training clips were made with F5-TTS, whose
weights are CC BY-NC 4.0.
