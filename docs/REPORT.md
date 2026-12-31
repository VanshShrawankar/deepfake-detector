# Does a speech deepfake detector survive the real world?

Vansh Shrawankar · [live site](https://deepfake-detector-blond.vercel.app) · [code](../README.md)

## Abstract

I fine-tuned wav2vec 2.0 to tell real speech from synthesised and cloned speech, and tested it far outside
its training data. Version 1, trained only on ASVspoof 2019 LA, reaches a 3.15% equal error rate (EER) on that
benchmark, but 23.5% on internet clips (In-the-Wild) and 48.1% on 720 clips made for this project with
three voice-cloning tools from 2026, where 50% is chance. At a fixed cutoff it fails in two opposite
directions: compression makes real voices look fake, and noise makes fakes look real. Version 2 addresses this
with damaged training audio, more varied data split by speaker, a cutoff aimed at missed fakes, and an
"unsure" verdict. On the same clips, its EER is 4.9% instead of 20.8% on held-out In-the-Wild speakers, and 5.6%
instead of 48.1% on the 2026 clones, including 3.3% on a cloning tool it never trained on. It is slightly worse on
clean telephone sound, and a test on a truly new source is still missing. The detector runs entirely in the visitor's browser.

<!-- status:start (scripts/update_docs.py) -->
> **Status:** version 2 is live. Version 3 is trained and tested, but it failed one check of the release rule, so it stays an experiment. All versions were tested on exactly the same clips.
<!-- status:end -->

## 1. Introduction

Cloned voices are used in phone fraud. Published detectors often report very low error rates, but Müller et
al. (2022) showed that these fall apart on audio from another source. This project asks three questions:

1. How much of a benchmark score is left on other audio, including clones made with current tools?
2. What do phone lines, compression and noise do to the two kinds of error?
3. Does training on damaged and more varied audio fix it?

## 2. Data

| Dataset | Real / fake clips | Role in version 1 | Role in version 2 |
|---|---|---|---|
| ASVspoof 2019 LA train and dev | 5,128 / 45,096 | training, choosing the cutoff | the same |
| ASVspoof 2019 LA eval | 7,355 / 63,882 | test | test |
| In-the-Wild, 54 speakers | 19,963 / 11,816 | test | 33 speakers train, 5 choose the cutoff, 16 test |
| 2026 fakes, 80 LibriSpeech speakers | 916 / 920 | test (24 speakers) | 48 speakers train, 8 choose the cutoff, 24 test |

**2026 fakes.** LibriSpeech speakers were cloned with Chatterbox, F5-TTS and Qwen3-TTS, reading neutral
sentences. Two shortcuts had to be closed. LibriSpeech comes from MP3 files and the clones do not, so the clones
get a similar MP3 pass, and then every clip goes through the same processing. Afterwards a simple classifier
could no longer find the earlier MP3 pass (52% right; 50% is guessing). Chatterbox also adds an inaudible
watermark, which a detector could learn instead of fake speech, so its clips are used for testing only.

**Splits by speaker.** If one person's clips were in both training and test, the model could recognise the
person instead of the fake. So In-the-Wild and the 2026 fakes are split by speaker. The lists are fixed and
saved, and the code refuses to test on a speaker that a model has already used.

## 3. Method

**Model.** The front-end is `facebook/wav2vec2-base`, pretrained on unlabelled speech. Its top 4 of 12 layers are
fine-tuned with a learning rate of 1e-5, and the rest stay frozen. A learned weighted mix of all layers is
pooled into its mean and standard deviation over time, and a small network turns that into one score. The
classifier's learning rate is 1e-3. About 28.7 million numbers are trained. Input is 16 kHz mono in windows
of 64,600 samples (about 4 seconds), normalised for loudness. A longer clip gets the average of its windows.

**Training.** Version 1 trained for 10 epochs on ASVspoof with a class-weighted loss, since fakes outnumber real
clips about nine to one. The epoch with the lowest validation EER is kept (epoch 9).

**Version 2** changes three things. Half of the training clips, real and fake alike, get noise at 0 to 25 dB, a
landline, 2G or internet codec, MP3 or a low sample rate. In-the-Wild and the 2026 fakes are added, with real
and fake weighted equally within each dataset, so that "sounds like dataset X" is no hint. And the
cutoff is chosen for at most 2% missed fakes on validation clips, with the 5% closest to it called unsure.

## 4. Experiments

- **EER** measures how well the scores separate real from fake, whatever the cutoff. Intervals are 95%
  bootstrap intervals over clips.
- **Missed fakes and false alarms** use one cutoff, fixed on validation clips. This is what a user would
  experience.
- **Damaged audio:** a fixed sample of 10,000 ASVspoof eval clips goes through each condition.
- **Before and after:** both versions score exactly the same clips.

## 5. Version 1 results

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

**2026 fakes** (360 real and 360 cloned clips of 24 speakers): EER 48.1% [44.2, 51.4]. At the fixed cutoff it
misses 61.7% of the clones and calls 31.9% of the real voices fake. The tools differ a lot:

| Tool | Clips | Clones caught |
|---|---|---|
| F5-TTS | 120 | 81.7% |
| Chatterbox | 120 | 26.7% |
| Qwen3-TTS | 120 | 6.7% |

**Within ASVspoof,** one attack stands out: A10 has a 9.8% EER, and 59% of its clips are missed at the fixed
cutoff. It is a neural text-to-speech system that uses a WaveRNN vocoder. No other attack is above 4% EER.

## 6. Versions 1, 2 and 3

Version 2 is the live one. Version 3 adds Indian voices and practice on attacked clips. It was not released, because it got
one point worse on In-the-Wild. The [technical report](TECHNICAL_REPORT.md) explains it. The text below compares versions 1 and 2.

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

In-the-Wild here covers only the 16 held-out speakers, so version 1's numbers differ from section 5.

**One cloning tool at a time.** Each tool's 120 clones are compared with the same 360 real clips.

<!-- tools:start (scripts/update_docs.py) -->
| Cloning tool | Clones | EER: v1 / v2 / v3 | Missed: v1 / v2 / v3 | Unsure: v2 / v3 |
|---|--:|--:|--:|--:|
| Chatterbox (**never trained on**) | 120 | 50.8% / 3.3% / 3.3% | 73.3% / 2.5% / 0.8% | 7.5% / 3.3% |
| F5-TTS | 120 | 25.0% / 2.6% / 2.4% | 18.3% / 2.5% / 0.8% | 3.3% / 1.7% |
| Qwen3-TTS | 120 | 59.2% / 8.3% / 6.7% | 93.3% / 15.0% / 6.7% | 16.7% / 10.0% |
<!-- tools:end -->

Chatterbox is the fairest row, because none of its clones were used for training or for the cutoff. Qwen3-TTS
stays the hardest, although version 2 trained on it.

**Damaged audio.** "Hiss" is white noise, the one kind of damage that no version practised on.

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

**Within ASVspoof the picture is mixed.** The overall EER barely moves, and that hides changes in both directions.
A10, version 1's weak spot, improves from 9.8% to 3.9% EER. But A18, a voice-conversion attack, gets worse, from 3.9%
to 9.4%, and version 2 misses 42% of its clips (25% before). A13 and A17 are also slightly worse.

### Read these numbers with care

<!-- caveats:start (scripts/update_docs.py) -->
- **In-the-Wild is no longer a new source for version 2.** It trained on 33 other speakers from the same collection. The test speakers were held out, but the recordings come from the same source, so expect worse results on audio from somewhere else. Version 1 never saw any of it.
- **The In-the-Wild test has only 16 speakers.** The 95% intervals cover the luck of which clips were tested, not which speakers.
- **My 2026 fakes were all made the same way,** in training and in the test. Only the speakers are new, and for Chatterbox also the cloning tool.
- **About one point worse on clean phone sound.** The EER went from 3.0% to 4.3% with plain 8 kHz sound, and from 4.2% to 5.3% after a landline call (G.711).
- **Noise as loud as the voice (0 dB) is still hard.** EER 22.4% to 18.1%, and version 2 is unsure about 78.5% of those clips.
- **The 2% goal for missed fakes was not met on the tests.** The cutoff misses under 2% on validation clips, but 6 to 7% on the three test sets. I did not move it afterwards, because that would be tuning on test data.
<!-- caveats:end -->

## 7. Discussion

**The benchmark measured the wrong thing.** On ASVspoof the model separates real from fake almost perfectly,
even for attack types missing from training. That did not carry over to other recordings and newer tools. It
seems to have learned what ASVspoof's fakes sound like, not what fakes in general sound like.

**A good EER can hide a useless detector.** With light noise the EER is still 7.8%, yet at the fixed cutoff 65%
of fakes get through. The scores still separate the classes, but all of them have moved, so the old cutoff is in
the wrong place. That is why this report always shows both.

**The two failures pull in opposite directions,** so no single cutoff fixes them. Loosening it for compressed
calls lets more noisy fakes through. The model itself has to change, which is the reason for version 2.

**Moving the cutoff was not enough.** I also gave version 1 a new cutoff, chosen exactly like version 2's. It then
called 86% of real voices fake on the 2026 set and nearly all of them on In-the-Wild. So the improvement comes from
the training, not from the cutoff.

**What version 2 does and doesn't show.** Training on damage clearly helps with damage, and even with hiss, which it
never practised on. The Chatterbox result suggests that it learned something about modern cloning in general, but
those clones share their speakers' source and their processing with the training clips. A fair test of real-world
use would need a new collection that neither version has seen. The Indian Voices set was such a
collection, and version 2 did badly on it ([technical report](TECHNICAL_REPORT.md)).

## 8. Running in the browser

Each version is exported to ONNX with 8-bit weights (135 MB instead of 381 MB) and compared with the original on
2,000 fixed clips. For both versions the EER is unchanged on ASVspoof and In-the-Wild, and the verdict is the same
for at least 99.6% of clips. This only checks the export; section 6 has the real results. The
site prepares audio exactly as in training, and an automated test compares the two. A 4-second window takes
about 0.1 seconds on an Apple M3's graphics chip.

## 9. Limitations

- **Few speakers.** In-the-Wild's test part has 16 speakers and the 2026 set 24. The intervals resample
  clips, not speakers, so they understate the uncertainty.
- **Three cloning tools** can't stand for all of them. Two of the three are also in version 2's training;
  only Chatterbox shows how it handles an unseen tool.
- **Practice resembles the test.** Version 2 trains on the kinds of damage it is tested on. White noise was left
  out of training as a fairer check.
- **Simulated calls.** The codecs are real, but packet loss, handset microphones and real rooms are not
  modelled.
- **Mostly English,** adult speech.
- **Benchmark shortcuts.** ASVspoof 2019 has cues unrelated to synthesis, such as the length of silences.

## 10. Ethics

- **Consent.** Only LibriSpeech speakers, who recorded for public release, were cloned, with neutral
  sentences: no names, money or instructions. The set of clones is private. Four short clones are on
  the site, labelled as synthetic.
- **Privacy.** Audio never leaves the visitor's device.
- **Misuse.** A detector can be used to dismiss a genuine recording or to accuse someone. The site and model card
  say that a result is not proof in either direction, and the site shows its error rates.

## References

- Wang et al., *ASVspoof 2019: A large-scale public database of synthesized, converted and
  replayed speech*, 2020
- Müller et al., *Does Audio Deepfake Detection Generalize?*, 2022 (In-the-Wild)
- Frank & Schönherr, *WaveFake: A Data Set to Facilitate Audio Deepfake Detection*, 2021
- Baevski et al., *wav2vec 2.0*, 2020; Babu et al., *XLS-R*, 2021
- Kinnunen et al., *t-DCF: a Detection Cost Function for the Tandem Assessment of Spoofing
  Countermeasures and Automatic Speaker Verification*, 2018
- Jung et al., *AASIST*, 2022
