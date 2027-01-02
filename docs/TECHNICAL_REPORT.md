# Fooled by accident, fooled on purpose: testing a voice-deepfake detector on Indian speech and adversarial attacks

Vansh Shrawankar · December 2026, updated 2 January 2027 · [live detector](https://deepfake-detector-blond.vercel.app) · [code](https://github.com/VanshShrawankar/deepfake-detector)

## Abstract

Version 2 of a public voice-deepfake detector reaches equal error rates (EER) of 3 to 6% on three test sets. I test it on
1,262 real and cloned clips in six Indian languages and Indian English, and find a 28.8% EER [23.6, 34.0] with 56% of real
voices called fake. Real speakers of the same languages from a second collection are called fake only 0 to 12% of
the time, so the failure follows the recordings and not the languages. I then attack the detector with access to its
weights. A change with a millionth of the voice's energy (60 dB) flips 82% of correct verdicts on fakes and 83% on real
clips; at 40 dB it is 99%. MP3 and Opus appear to stop this attack, but an attack built for them still flips 33
to 58% at 40 dB. Version 3 adds Indian training speakers and adversarial training. Its EER on the Indian set is 10.9% [8.2, 13.8]
and it is better on two of the three older test sets, but the gain comes from recording collections it trained on: on Hindi
from an unseen collection the EER is 24.4%, against 21.8% before. It resists only the quietest attacks better. On In-the-Wild
it is 1.0 points worse, so it fails a release rule fixed before training, and version 2 stays live.

**Update (section 7).** Larger tests change the picture. On MLAAD, an outside benchmark of 64 text-to-speech tools, every
version is close to guessing (about 45% EER). On a second Indian set with 36 Indian English speakers and text-to-speech
fakes, text-to-speech is harder to catch than voice conversion for every version. On 500 + 500 clips, an adaptive attack
flips 87% of version 2's correct verdicts on fakes; phone channels undo much of it, and a random input defence blocks most
quiet attacks but roughly doubles the clean error rate on two tests. Version 3.1, trained from version 2 with more Indian
data and recording-variety augmentation, lowers the error rate on nearly every test, but its stricter cutoff calls many
more real voices fake and it is easier to attack in the real-to-fake direction. It fails two of eight checks of its own
release rule, so version 2 stays live.

## 1. Introduction

Cloned voices are used in fraud, and detectors for them are mostly trained and tested on English studio speech. The
[first report](REPORT.md) of this project showed how a detector with a 3.2% equal error rate (EER) on the standard
benchmark was close to guessing on new cloning tools, and how damaged and more varied training audio repaired most of
that. This report asks two further questions about the repaired model, **version 2**, which runs on the live site:

1. Does it work on Indian languages and Indian English?
2. Can somebody who has the model fool it on purpose?

It then describes **version 3**, a training run meant to fix both, and the rule that decided that it may not replace
version 2.

> **Status.** Version 2 is live. Version 3 is an experiment and was not released. Sections 4 and 5 describe version 2, with
> version 3 next to it in the tables. Section 6 is about version 3.

## 2. Data

**Training data of version 2.** ASVspoof 2019 LA, 33 speakers of In-the-Wild, and 48 LibriSpeech speakers cloned with F5-TTS
and Qwen3-TTS. No Indian languages were added on purpose.

**Indian Voices.** I built a set of 1,440 real and 1,442 fake clips in Marathi, Tamil, Telugu, Gujarati, Bengali, Hindi and
Indian English. The real clips come from Google's OpenSLR collections, FLEURS and CMU ARCTIC. The fakes were made with
kNN-VC, OpenVoice V2 and Chatterbox. 64 named speakers are split into train, validation and test, and Chatterbox only
clones test speakers. The test part has 630 real and 632 fake clips. AI4Bharat's datasets and models were left out,
because they need a login. The [dataset card](DATASET_CARD_INDIAN.md) has the counts, licences and known problems.

**Shortcuts.** Real and fake clips get the same trimming, loudness, band limit and MP3 passes. Clip length, loudness or
high-frequency energy alone then tell real from fake only 50 to 51% of the time. Seven such features together still
reach 69%, so some easy cues remain.

## 3. Method

**Model.** wav2vec 2.0 base with its top 4 of 12 layers fine-tuned, a learned mix of all layers, mean and standard
deviation over time, and a small classifier. Input is 4 seconds of 16 kHz audio. The output is one score, and the cutoff
and the "unsure" band around it were fixed on each version's own validation clips. Version 2's are the ones on the live site.

**Metrics.** EER measures how well scores separate real from fake. *Missed fakes* and *false alarms* use the fixed
cutoff. EER intervals for the Indian set redraw whole speakers, because clips of one person are alike. They are left out
for groups with fewer than three speakers. Other intervals are 95% Wilson intervals.

**Attack.** The attacker has the model file, which is realistic because it is public. Projected gradient descent (PGD;
Madry et al., 2018) changes the waveform in 20 steps to push the score towards the wrong side. The change is limited by
its signal-to-noise ratio: at 40 dB it has 1/10,000 of the voice's energy. Attacked clips are rounded to 16 bits, scored,
and scored again after low-bitrate MP3 and Opus. An attack counts as successful only if a clip with a correct, firm
verdict gets the opposite firm verdict; clips pushed into the unsure band are counted separately.

The **stronger attack** averages each step over the plain clip, MP3, Opus and random noise (expectation over
transformation, EOT; Athalye et al., 2018), so that the change survives them. Codecs have no
gradient, so a filter that keeps the same frequencies as the codec stands in for them (section 5).

## 4. Results: Indian voices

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

At its fixed cutoff, version 2 calls 56% of the real voices fake, against 1 to 5% on its three earlier test sets. The EER
of 29% shows that moving the cutoff would not be enough. The three cloning tools
differ little, and their intervals overlap.

**It is not the languages.** (This paragraph is about version 2.) All five languages with many false alarms come from one source, OpenSLR. So I scored real
speakers of the same languages from FLEURS:

<!-- recordings:start (scripts/build_lab_data.py) -->
| Real voices called fake by v2 | FLEURS, as recorded | FLEURS, processed | OpenSLR, as recorded | OpenSLR, processed |
|---|--:|--:|--:|--:|
| Marathi | 1.7% [0.3, 8.9] | 1.7% [0.3, 8.9] | 93.3% [84.1, 97.4] | 100.0% [94.0, 100.0] |
| Tamil | 10.0% [4.7, 20.1] | 10.0% [4.7, 20.1] | 43.3% [31.6, 55.9] | 50.0% [37.7, 62.3] |
| Telugu | 11.7% [5.8, 22.2] | 1.7% [0.3, 8.9] | 55.0% [42.5, 66.9] | 80.0% [68.2, 88.2] |
| Gujarati | 0.0% [0.0, 6.0] | 0.0% [0.0, 6.0] | 43.3% [31.6, 55.9] | 66.7% [54.1, 77.3] |
| Bengali | 11.7% [5.8, 22.2] | 5.0% [1.7, 13.7] | 37.0% [25.4, 50.4] | 68.5% [55.3, 79.3] |
<!-- recordings:end -->

FLEURS voices mostly pass, OpenSLR voices often don't, in the same language and with the same processing. My MP3 passes
make it worse for OpenSLR, but the problem is there without them. What exactly the model dislikes about these
recordings is unknown. This matters for how such results are read: a table of error rates "per language" would have
blamed the languages.

**Indian English and Hindi fail the other way.** There, false alarms are lower (13% and 10%), but about half of the fakes
are missed. With 2 test speakers for Indian English, that number is only a hint.

**Phone calls and voice notes.** The same clips after phone and internet codecs and noise:

<!-- indian-damage:start (scripts/build_lab_data.py) -->
| Sound | Version | EER [95%] | Missed fakes | False alarms | Unsure |
|---|--:|--:|--:|--:|--:|
| Undamaged | v2 | 28.8% [23.6, 34.0] | 13.9% | 56.0% | 20.5% |
| Undamaged | v3 | 10.9% [8.2, 13.8] | 18.8% | 2.7% | 12.3% |
| Phone-quality sound | v2 | 33.8% [28.3, 39.0] | 20.1% | 51.3% | 24.6% |
| Landline call | v2 | 28.9% [23.5, 34.3] | 22.5% | 38.7% | 27.5% |
| 2G mobile call | v2 | 29.1% [24.4, 34.6] | 17.6% | 50.0% | 30.3% |
| 2G mobile call | v3 | 13.3% [10.5, 16.7] | 23.1% | 6.3% | 12.8% |
| Low-quality MP3 | v2 | 39.2% [34.9, 45.6] | 21.0% | 63.2% | 29.1% |
| Internet call | v2 | 34.2% [29.3, 40.2] | 14.2% | 68.3% | 21.0% |
| Internet call | v3 | 16.8% [13.0, 21.0] | 24.8% | 9.0% | 14.6% |
| Light noise | v2 | 28.9% [24.0, 33.6] | 7.6% | 67.5% | 18.0% |
| Clear noise | v2 | 30.7% [25.5, 36.8] | 7.9% | 68.9% | 37.9% |
| Loud noise | v2 | 34.3% [30.9, 39.5] | 12.3% | 65.9% | 63.5% |
| Noise as loud as the voice | v2 | 39.4% [36.1, 42.7] | 37.7% | 40.6% | 95.5% |
| Scam call | v2 | 31.9% [27.7, 37.6] | 18.7% | 50.2% | 45.2% |
| Hiss | v2 | 36.4% [31.3, 41.1] | 4.4% | 87.5% | 23.4% |
<!-- indian-damage:end -->

## 5. Results: attacks

For each version, the same 500 real and 500 fake clips were drawn evenly from ASVspoof 2019, In-the-Wild, the 2026 clones and Indian Voices, all from
test speakers. The table counts the ones with a correct, firm verdict before the attack: 417 real and 419 fake for version 2,
450 and 413 for version 3. The stronger attack is slow, so it ran on 32 of each with 30 steps.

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

**Uncompressed, almost every verdict can be flipped.** On version 2 at 40 dB the attack worked on 415 of 419 fakes and 414 of 417 real clips.
The unsure band catches some clips at 60 dB, and hardly any above that.

**Compression is not a defence.** The standard attack mostly breaks in MP3 or Opus. The stronger one does not: at 40 dB,
in this small test, 33 to 58% of version 2's verdicts are flipped after compression, and at 30 dB 60 to 85%. Part of the
fake-to-real rate after MP3 is not the attack at all, because MP3 alone already flips 8% of the fakes.

**A warning about weak attacks.** My first version of the stronger attack was *weaker* than the standard one: at 60 dB it
flipped 1 of 15 fakes, while the standard one flipped 73% in the same small test. Two mistakes caused it. The gradient through MP3 was about 40 times larger than
the plain one and decided the direction alone. And it was passed straight through the codec, so it pointed at high
frequencies that the codec removes. Now every transformation counts equally, and gradients are filtered by what each codec
keeps. In a small check at 40 dB, an attack aimed only at MP3 then fooled the model on 7 of 8 clips after MP3, up from 2 of 8. Had I
trusted the first version, I would have reported that compression protects the detector. Both mistakes are now covered by
tests.

## 6. Version 3

Version 3 starts from version 2's weights and changes two things:

- **Data:** the Indian training speakers are added. Real and fake count equally within each dataset, as before.
- **Adversarial training:** on a quarter of the batches, three PGD steps look for the change that fools the current model
  best, at 30 to 60 dB, and the model then learns from the changed clips with their true labels.

It ran for four epochs, and the second had the lowest validation EER (2.5%). The cutoff and the unsure band were set again on
validation clips, in the same way as for version 2.

**The rule.** It could replace version 2 only with a lower EER on Indian Voices, **and** fewer successful attacks in both
directions, also for the stronger attack, **and** at most 0.5 points more EER on ASVspoof 2019, In-the-Wild and the 2026 clones.
The rule is code (`eval/gate.py`) and was fixed before training. Attack rates are averages over the four loudness levels.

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

**It failed, so it was not released.** On In-the-Wild the EER rose by 1.0 points, with a 95% interval of 0.5 to 1.5. The
other older tests improved, and so did all eleven kinds of damaged audio, although the changes for 2G calls and Opus could be luck
([full tables](REPORT.md#6-versions-1-2-and-3)). It would have been easy to argue for an exception, which is why the rule came first.

**Indian voices, or these recordings?** The Indian test speakers were new to version 3, but most of the collections were not.
Split by collection:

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

The EER falls where version 3 had trained on other speakers from the same collection. On FLEURS Hindi, which was never in
its training, it does not. So the headline 28.8% to 10.9% mostly shows that the model adapted to those recordings. It does
not show that it now handles Indian speech in general. Two more warnings: on the Indian set it misses more clones made with
Chatterbox, the tool no version trained on (38% instead of 20%), and more than half of the Indian English fakes.

**Did it only learn that OpenSLR means real?** No. It calls 0 to 8% of real voices fake in both collections, and
it still catches 92% of the fakes made from OpenSLR voices:

<!-- recordings-v3:start (scripts/build_lab_data.py) -->
| Real voices called fake by v3 | FLEURS, as recorded | FLEURS, processed | OpenSLR, as recorded | OpenSLR, processed |
|---|--:|--:|--:|--:|
| Marathi | 1.7% [0.3, 8.9] | 1.7% [0.3, 8.9] | 0.0% [0.0, 6.0] | 5.0% [1.7, 13.7] |
| Tamil | 1.7% [0.3, 8.9] | 1.7% [0.3, 8.9] | 0.0% [0.0, 6.0] | 5.0% [1.7, 13.7] |
| Telugu | 6.7% [2.6, 15.9] | 5.0% [1.7, 13.7] | 0.0% [0.0, 6.0] | 0.0% [0.0, 6.0] |
| Gujarati | 0.0% [0.0, 6.0] | 0.0% [0.0, 6.0] | 3.3% [0.9, 11.4] | 8.3% [3.6, 18.1] |
| Bengali | 3.3% [0.9, 11.4] | 5.0% [1.7, 13.7] | 0.0% [0.0, 6.6] | 0.0% [0.0, 6.6] |
<!-- recordings-v3:end -->

**Attacks.** Adversarial training helps with the quietest changes: at 60 dB the standard attack flips 63% of the fakes and
52% of the real clips, instead of 82% and 83%. At 40 dB it still flips 94% and 90%. Many of the clips that no longer flip end up in the
unsure band. After compression, the stronger attack flips 23 to 39% at 40 dB, instead of 33 to 58%, but with about 30
clips each those ranges overlap. This is a more expensive attack, not a safe detector.

## 7. Bigger tests and version 3.1

The four weak spots above (small test sets, unseen recordings, voice conversion only, attacks) were measured again, and
version 3.1 was trained to fix them. The release rule, `RELEASE_RULE_V3_1.md`, and the list of outside benchmarks,
`splits/outside_benchmarks.json`, were committed before any new score existed.

**Data.** A second Indian set (`docs/DATASET_CARD_INDIAN.md`): 30 Indian English speakers from the Speech Accent Archive
and 4 from L2-ARCTIC, FLEURS in six languages held out completely, and fakes from two voice-conversion tools (kNN-VC,
OpenVoice) and four text-to-speech tools (XTTS-v2, MMS-TTS, and the never-trained-on Chatterbox and Piper). Outside
benchmarks: MLAAD-tiny English and German (64 and 15 tools), six commercial voice services, and 331 real Indian lecturers.

**Version 3.1.** Trained from version 2 for four epochs (3.2 hours on a T4): In-the-Wild counts double, one batch in
ten is adversarial (two steps), the learning rate is lower than version 3's, and training adds room echo, microphone
colour, volume changes and phone and voice-note channels. Its cutoff is chosen on validation clips only, as before.

**The attack** follows one transform per step (none, MP3, Opus, noise) with momentum and stops early once a clip is
firmly fooled. On 24 clips it was as strong as the full attack for fakes and slightly weaker for real clips (6 of 8
flipped against 8 of 8), and it is 2.2 times faster. The first large run used 125 + 125 clips by mistake (the clip count
covers all test sets together); the numbers below are the rerun with 500 + 500.

### 7.1 All versions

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

### 7.2 Indian voices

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

Text-to-speech fakes are harder than voice-conversion fakes for every version. On FLEURS, held out from all training,
version 3.1 is a little better than version 2 (19.0% against 21.9% EER) but calls 65% of real FLEURS clips fake at its
cutoff. Piper, never trained on, gets harder for versions 3 and 3.1 than for version 2 (16.3% to 40.4%), so training
on some Indian text-to-speech tools did not transfer to another.

### 7.3 Outside benchmarks

<!-- weak-outside:start (scripts/weakspots_docs.py) -->
| Outside benchmark | Real / fake | v2: EER; missed / false alarms | v3 | v3.1 |
|---|---|---|---|---|
| MLAAD English, all 64 tools | 6,070 / 6,400 | 44.8% [38.4, 54.7]; 56.8% / 33.0% | 45.5% [38.8, 56.0]; 57.7% / 34.4% | 45.6% [39.2, 54.4]; 29.7% / 61.4% |
| MLAAD English, tools no version trained on | 6,070 / 6,000 | 45.1% [38.7, 54.4]; 57.2% / 33.0% | 46.2% [39.4, 55.3]; 58.8% / 34.4% | 46.2% [39.8, 54.3]; 30.9% / 61.4% |
| MLAAD German | 1,320 / 1,500 | 46.2% [37.0, 54.9]; 41.4% / 52.3% | 47.0% [40.3, 53.0]; 54.1% / 37.6% | 46.5% [39.6, 52.8]; 11.5% / 88.5% |
| Commercial voices | 933 / 933 | 17.3% [11.1, 23.8]; 38.2% / 4.0% | 25.0% [16.8, 35.6]; 36.8% / 5.1% | 22.8% [16.0, 29.8]; 20.5% / 26.5% |

MLAAD's real clips come from few audiobook readers (M-AILABS), so its ranges are wide. None of these clips was used for training or for a cutoff.
<!-- weak-outside:end -->

All versions are near chance on MLAAD, also on the tools none of them trained on. This is the main result of this
section: tests built by the same person who trains the detector overstate how well it generalises.

### 7.4 Attacks and the input defence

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

<!-- weak-defence:start (scripts/weakspots_docs.py) -->
| v2 on clean audio | Real / fake | EER plain | EER defended | False alarms plain | defended |
|---|---|---|---|---|---|
| in the wild test | 500 / 500 | 5.2% | 11.0% | 1.2% | 4.0% |
| generated fakes test | 360 / 360 | 5.6% | 10.6% | 5.0% | 19.2% |
| asvspoof2019 la eval | 500 / 500 | 3.0% | 4.4% | 1.6% | 13.0% |
| indian voices test | 500 / 500 | 29.0% | 30.0% | 55.2% | 76.8% |
<!-- weak-defence:end -->

The defence averages 8 randomised copies of each clip (up to 10 ms shift, a random 5 to 8 kHz band limit, noise 20 to
30 dB below the speech) and is attacked through that randomness (EOT). It blocks nearly all attacks at 60 and 50 dB,
but not at 30 dB, and it doubles the clean error rate on In-the-Wild and my 2026 fakes. Its attack used a smaller,
different sample of clips, so the two rows are not a paired comparison.

### 7.5 The release rule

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

Version 3.1's cutoff sits much higher than version 2's (4.33 against -3.67 on its logit scale). It was chosen, as for
version 2, to miss at most 2% of fakes on validation clips, but with Indian clips in the validation set that costs
20.8% false alarms there. So 3.1 misses far fewer fakes and calls far more real voices fake, and a real voice needs a
smaller push to cross the cutoff, which is why the real-to-fake attack works better on it.

## 8. Limitations

- **Language and source are mixed up** in the Indian set. The FLEURS check separates them for real voices only.
- **Only one unseen Indian collection,** Hindi from FLEURS, with 119 real and 119 fake clips and no speaker names.
- **One training run.** Version 3 was trained once, so differences between runs are not measured. New data and adversarial training
  were added together, so their effects can't be separated.
- **Few speakers:** 19 named test speakers, two each for Bengali and Indian English.
- **Mostly voice conversion.** Only 57 test clones come straight from text.
- **The stronger attack was tested on few clips,** 26 to 31 of each kind, so its intervals are wide.
- **Digital attacks only.** Playing an attacked clip over a loudspeaker or a real phone call was not tested.
- **No claim about people hearing the changes.** The loudness is measured, but nobody was asked.
- **Near chance on an outside benchmark.** On MLAAD every version is about 45% EER. The detector should not be trusted
  on sources unlike its training data.
- **Few speakers where it matters most.** In-the-Wild's test has 16 speakers, FLEURS names no speakers, and MLAAD's real
  clips come from a few audiobook readers, so several ranges are wide or too narrow.
- **One run of version 3.1,** with many changes at once (data, weights, augmentation, adversarial share, learning rate).
- **The fast attack is slightly weaker** than the full one on real clips, so attack success may be a little understated.

## 9. Ethics

Only speakers of public research datasets were cloned. The Indian clones are private, and none of them are on
the website. Its samples are a few LibriSpeech clones, labelled as fakes.
Publishing an attack on one's own detector helps attackers a little, but the method is standard, and users are better
off knowing that a verdict can be manipulated. The site says that a result is not proof in either direction.

## References

- Athalye et al., *Synthesizing Robust Adversarial Examples*, 2018 (EOT)
- Athalye, Carlini and Wagner, *Obfuscated Gradients Give a False Sense of Security*, 2018
- Baas et al., *Voice Conversion With Just Nearest Neighbors*, 2023 (kNN-VC)
- Baevski et al., *wav2vec 2.0*, 2020
- Conneau et al., *FLEURS: Few-shot Learning Evaluation of Universal Representations of Speech*, 2022
- He et al., *Open-source Multi-speaker Speech Corpora for Building Gujarati, Kannada, Malayalam, Marathi, Tamil and Telugu
  Speech Synthesis Systems*, 2020 (OpenSLR 64, 65, 66, 78)
- Kominek and Black, *The CMU Arctic Speech Databases*, 2004
- Madry et al., *Towards Deep Learning Models Resistant to Adversarial Attacks*, 2018
- Müller et al., *Does Audio Deepfake Detection Generalize?*, 2022 (In-the-Wild)
- Pratap et al., *Scaling Speech Technology to 1,000+ Languages*, 2023 (MMS)
- Qin et al., *OpenVoice: Versatile Instant Voice Cloning*, 2023
- Wang et al., *ASVspoof 2019*, 2020
- Müller et al., *MLAAD: The Multi-Language Audio Anti-Spoofing Dataset*, 2024
- Weinberger and Kunath, *The Speech Accent Archive*, 2011
- Zhao et al., *L2-ARCTIC: A Non-native English Speech Corpus*, 2018
- Casanova et al., *XTTS: a Massively Multilingual Zero-Shot Text-to-Speech Model*, 2024
