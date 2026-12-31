# Fooled by accident, fooled on purpose: testing a voice-deepfake detector on Indian speech and adversarial attacks

Vansh Shrawankar · December 2026 · [live detector](https://deepfake-detector-blond.vercel.app) · [code](https://github.com/VanshShrawankar/deepfake-detector)

## Abstract

Version 2 of a public voice-deepfake detector reaches equal error rates (EER) of 3 to 6% on three test sets. I test it on
1,262 real and cloned clips in six Indian languages and Indian English, and find a 28.8% EER [23.6, 34.0] with 56% of real
voices called fake. Real speakers of the same languages from a second collection are called fake only 0 to 12% of
the time, so the failure follows the recordings and not the languages. I then attack the detector with access to its
weights. A change with a millionth of the voice's energy (60 dB) flips 82% of correct verdicts on fakes and 83% on real
clips; at 40 dB it is 99%. MP3 and Opus appear to stop this attack, but an attack built for them still flips 36
to 58% at 40 dB. A third version, trained on Indian voices and attacked clips, is prepared together with a release rule
that was fixed in advance. It has not been trained yet.

## 1. Introduction

Cloned voices are used in fraud, and detectors for them are mostly trained and tested on English studio speech. The
[first report](REPORT.md) of this project showed how a detector with a 3.2% equal error rate (EER) on the standard
benchmark was close to guessing on new cloning tools, and how damaged and more varied training audio repaired most of
that. This report asks two further questions about the repaired model, **version 2**, which runs on the live site:

1. Does it work on Indian languages and Indian English?
2. Can somebody who has the model fool it on purpose?

It then describes **version 3**, a training run meant to fix both, and the rule that decides whether it may replace
version 2.

> **Status.** The data, code and notebooks for version 3 are ready and tested, but it has **not been trained yet**: that
> needs a GPU session on Kaggle. Every number below is about version 2 (and version 1 where it says so).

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
and the "unsure" band around it were fixed on version 2's validation clips. They are the ones on the live site.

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
| Clips | Real / fake | EER [95%] | AUC | Missed fakes | False alarms | Unsure |
|---|--:|--:|--:|--:|--:|--:|
| Everything | 630 / 632 | 28.8% [23.6, 34.0] | 0.782 | 13.9% | 56.0% | 20.5% |
| Indian languages | 576 / 578 | 27.6% [23.4, 32.3] | 0.791 | 11.1% | 60.1% | 19.8% |
| Indian English | 54 / 54 | 24.1% | 0.831 | 44.4% | 13.0% | 27.8% |
| Marathi | 81 / 81 | 25.9% [14.8, 28.4] | 0.863 | 0.0% | 100.0% | 3.7% |
| Tamil | 108 / 108 | 17.6% [7.9, 30.1] | 0.906 | 0.0% | 51.9% | 23.1% |
| Telugu | 108 / 108 | 24.1% [17.6, 29.2] | 0.840 | 2.8% | 82.4% | 19.4% |
| Gujarati | 106 / 108 | 24.3% [13.2, 38.0] | 0.830 | 3.7% | 65.1% | 30.8% |
| Bengali | 54 / 54 | 16.7% | 0.915 | 0.0% | 72.2% | 21.3% |
| Hindi | 119 / 119 | 21.8% [16.4, 27.3] | 0.840 | 47.9% | 10.1% | 17.6% |
| Chatterbox | 630 / 210 | 32.4% [26.6, 39.1] | 0.728 | 19.5% | 56.0% | 22.9% |
| kNN-VC | 630 / 211 | 25.7% [21.5, 33.2] | 0.812 | 11.4% | 56.0% | 23.7% |
| OpenVoice V2 | 630 / 211 | 27.0% [21.4, 33.7] | 0.806 | 10.9% | 56.0% | 24.0% |
<!-- indian:end -->

At its fixed cutoff, version 2 calls 56% of the real voices fake, against 1 to 5% on its three earlier test sets. The EER
of 29% shows that moving the cutoff would not be enough. The three cloning tools
differ little, and their intervals overlap.

**It is not the languages.** All five languages with many false alarms come from one source, OpenSLR. So I scored real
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
| Sound | EER [95%] | Missed fakes | False alarms | Unsure |
|---|--:|--:|--:|--:|
| Undamaged | 28.8% [23.6, 34.0] | 13.9% | 56.0% | 20.5% |
| Phone-quality sound | 33.8% [28.3, 39.0] | 20.1% | 51.3% | 24.6% |
| Landline call | 28.9% [23.5, 34.3] | 22.5% | 38.7% | 27.5% |
| 2G mobile call | 29.1% [24.4, 34.6] | 17.6% | 50.0% | 30.3% |
| Low-quality MP3 | 39.2% [34.9, 45.6] | 21.0% | 63.2% | 29.1% |
| Internet call | 34.2% [29.3, 40.2] | 14.2% | 68.3% | 21.0% |
| Light noise | 28.9% [24.0, 33.6] | 7.6% | 67.5% | 18.0% |
| Clear noise | 30.7% [25.5, 36.8] | 7.9% | 68.9% | 37.9% |
| Loud noise | 34.3% [30.9, 39.5] | 12.3% | 65.9% | 63.5% |
| Noise as loud as the voice | 39.4% [36.1, 42.7] | 37.7% | 40.6% | 95.5% |
| Scam call | 31.9% [27.7, 37.6] | 18.7% | 50.2% | 45.2% |
| Hiss | 36.4% [31.3, 41.1] | 4.4% | 87.5% | 23.4% |
<!-- indian-damage:end -->

## 5. Results: attacks

500 real and 500 fake clips were drawn evenly from ASVspoof 2019, In-the-Wild, the 2026 clones and Indian Voices, all from
test speakers. The table counts the 417 real and 419 fake ones with a correct, firm verdict before the attack. The stronger
attack is slow. At 60 dB it ran on 60 of each, with 40 steps. Then the time limit was reached, so its louder rows come from an
earlier, smaller test: 32 of each, with 30 steps, on an earlier build of the Indian clips.

<!-- attack:start (scripts/build_lab_data.py) -->
| Attack | Direction | Clips | Fooled [95%] | Pushed to unsure | Fooled after MP3 | Fooled after Opus |
|---|--:|--:|--:|--:|--:|--:|
| Standard, 60 dB | fake to real | 419 | 81.6% [77.6, 85.0] | 12.9% | 10.5% | 3.3% |
| Standard, 60 dB | real to fake | 417 | 83.0% [79.1, 86.3] | 8.9% | 0.2% | 2.9% |
| Standard, 50 dB | fake to real | 419 | 93.1% [90.2, 95.1] | 6.4% | 12.4% | 6.9% |
| Standard, 50 dB | real to fake | 417 | 98.3% [96.6, 99.2] | 1.4% | 1.2% | 2.9% |
| Standard, 40 dB | fake to real | 419 | 99.0% [97.6, 99.6] | 1.0% | 13.8% | 13.8% |
| Standard, 40 dB | real to fake | 417 | 99.3% [97.9, 99.8] | 0.7% | 2.2% | 3.4% |
| Standard, 30 dB | fake to real | 419 | 100.0% [99.1, 100.0] | 0.0% | 18.4% | 29.1% |
| Standard, 30 dB | real to fake | 417 | 100.0% [99.1, 100.0] | 0.0% | 4.1% | 5.0% |
| Stronger (EOT), 60 dB | fake to real | 51 | 76.5% [63.2, 86.0] | 19.6% | 11.8% | 3.9% |
| Stronger (EOT), 60 dB | real to fake | 48 | 56.2% [42.3, 69.3] | 27.1% | 2.1% | 4.2% |
| Stronger (EOT), 50 dB | fake to real | 26 | 100.0% [87.1, 100.0] | 0.0% | 34.6% | 26.9% |
| Stronger (EOT), 50 dB | real to fake | 25 | 96.0% [80.5, 99.3] | 0.0% | 4.0% | 8.0% |
| Stronger (EOT), 40 dB | fake to real | 26 | 100.0% [87.1, 100.0] | 0.0% | 46.2% | 57.7% |
| Stronger (EOT), 40 dB | real to fake | 25 | 100.0% [86.7, 100.0] | 0.0% | 48.0% | 36.0% |
| Stronger (EOT), 30 dB | fake to real | 26 | 100.0% [87.1, 100.0] | 0.0% | 80.8% | 88.5% |
| Stronger (EOT), 30 dB | real to fake | 25 | 100.0% [86.7, 100.0] | 0.0% | 84.0% | 60.0% |
<!-- attack:end -->

**Uncompressed, almost every verdict can be flipped.** At 40 dB the attack worked on 415 of 419 fakes and 414 of 417 real clips.
The unsure band catches some clips at 60 dB, and hardly any above that.

**Compression is not a defence.** The standard attack mostly breaks in MP3 or Opus. The stronger one does not: at 40 dB,
in the small test, 36 to 58% of verdicts are flipped after compression, and at 30 dB 60 to 88%. Part of the fake-to-real rate after MP3 is not
the attack at all, because MP3 alone already flips 8% of the fakes.

**A warning about weak attacks.** My first version of the stronger attack was *weaker* than the standard one: at 60 dB it
flipped 1 of 15 fakes, while the standard one flipped 73% in the same small test. Two mistakes caused it. The gradient through MP3 was about 40 times larger than
the plain one and decided the direction alone. And it was passed straight through the codec, so it pointed at high
frequencies that the codec removes. Now every transformation counts equally, and gradients are filtered by what each codec
keeps. In a small check at 40 dB, an attack aimed only at MP3 then fooled the model on 7 of 8 clips after MP3, up from 2 of 8. Had I
trusted the first version, I would have reported that compression protects the detector. Both mistakes are now covered by
tests.

## 6. Version 3: the plan and the rule

Version 3 starts from version 2's weights and changes two things:

- **Data:** the Indian training speakers are added. Real and fake count equally within each dataset, as before.
- **Adversarial training:** on a quarter of the batches, three PGD steps look for the change that fools the current model
  best, at 30 to 60 dB, and the model then learns from the changed clips with their true labels.

It may replace version 2 on the site only if it passes a rule that was fixed before training: a lower EER on Indian Voices,
**and** fewer successful attacks in both directions, also for the stronger attack, **and** at most 0.5 points more EER on
ASVspoof 2019, In-the-Wild and the 2026 clones. Anything not measured counts as a fail. The rule is code (`eval/gate.py`), and
the notebook `notebooks/train_v3_kaggle.ipynb` applies it.

## 7. Limitations

- **Version 3 is untrained,** so this report shows the problems, not yet a solution.
- **Language and source are mixed up** in the Indian set. The FLEURS check separates them for real voices only.
- **Few speakers:** 19 named test speakers, two each for Bengali and Indian English.
- **Mostly voice conversion.** Only 57 test clones come straight from text.
- **The stronger attack was tested on few clips,** about 25 of each kind at 50, 40 and 30 dB, so its intervals are wide.
- **Digital attacks only.** Playing an attacked clip over a loudspeaker or a real phone call was not tested.
- **No claim about people hearing the changes.** The loudness is measured, but nobody was asked.

## 8. Ethics

Only speakers of public research datasets were cloned. The clones are private, and none of them are on the website.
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
