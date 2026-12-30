# Deepfake Detector, version 1

Listens to a short voice clip and scores whether it sounds like a **real person** or a
**computer-made (synthesised or cloned) voice**. It is small enough to run inside a web browser, so the
audio never has to leave the device. A student research project;
[the code is on GitHub](https://github.com/VanshShrawankar/deepfake-detector).

> **Never use it as proof that audio is real.** A "real" result only means that this model found no
> traces it knows. It misses many fakes, above all when there is background noise. Don't use it as
> proof that audio is fake either: it often mistakes compressed recordings of real people for fakes.

## Intended use

- Research, teaching and demonstrations of audio deepfake detection.
- One weak hint among others, alongside checks such as ringing back on a number you know.

**Not for** evidence in court or in a dispute, accusing or clearing someone, automatic blocking, identity
checks, or any decision about a person without human judgement.

## Model and training data

[wav2vec2-base](https://huggingface.co/facebook/wav2vec2-base) with its top 4 of 12 layers fine-tuned, a
learned mix of all layers, and a small classifier.

It was trained only on the [ASVspoof 2019](https://www.asvspoof.org/index2019.html) logical access
training set: studio-quality English speech, with fakes from six older speech synthesis and voice
conversion systems. The cutoff was chosen on that dataset's development set. It never trained on
In-the-Wild.

## Results

**In-the-Wild: audio from outside the training data**

| Tested on | Real / fake clips | EER % [95% CI] | AUC | Accuracy % | Balanced accuracy % | Missed fakes % | False alarms % |
|---|---|---|---|---|---|---|---|
| ASVspoof 2019 LA eval | 7,355 / 63,882 | 3.15 [2.95, 3.40] | 0.9959 | 89.47 | 94.03 | 11.71 | 0.22 |
| In-the-Wild | 19,963 / 11,816 | 23.54 [23.08, 24.04] | 0.8598 | 60.45 | 67.61 | 4.44 | 60.33 |

**Voices cloned with 2026 tools** (LibriSpeech speakers, 360 real and 360 cloned clips): EER 48.1%
[44.2, 51.4], which is **no better than guessing**. It caught 82% of the F5-TTS clones, 27% of the
Chatterbox ones and 7% of the Qwen3-TTS ones, and called 32% of the real voices fake.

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

## Limitations

- **It doesn't transfer well** to audio unlike its training data, as the In-the-Wild row shows.
- **It mostly fails on modern voice cloning,** which is not in its training data.
- **English only.** Other languages, accents, children's voices and singing are untested.
- **Benchmark shortcuts.** ASVspoof 2019 is known to have cues unrelated to synthesis, such as the
  length of silences. The low error rate there is weak evidence by itself.
- **The confidence shown is not a probability.** It is a rescaled score.

## This file

`model.int8.onnx` (135 MB, int8 ONNX) is the version the website uses. It was compared with the original
PyTorch model on a fixed sample, half real and half fake, using the first 4 seconds of each clip:

| Checked on | Clips | EER, original | EER, this file | Same verdict |
|---|---|---|---|---|
| ASVspoof 2019 LA eval | 1,000 | 3.40% | 3.40% | 99.9% |
| In-the-Wild | 1,000 | 21.00% | 21.00% | 99.7% |

**Input** `audio`: float32, shape (1, 64600), one window of 16 kHz mono audio. Shorter clips are repeated to
fill it. Loudness is normalised inside the model. **Output** `score`: higher means more likely real. At or
below -12.2126 the verdict is fake. For longer clips, average the scores of the windows.
`model.json` holds these settings.

## Licence

CC BY-NC 4.0: free for non-commercial use, with credit. wav2vec2-base is Apache 2.0, and ASVspoof 2019 is
available under ODC-By.
