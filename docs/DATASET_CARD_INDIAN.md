# Dataset card: Indian Voices

A voice-deepfake test and training set in six Indian languages and Indian English, made in December 2026 to
find out whether a detector trained mostly on English also works there.

> **The audio is not redistributed.** It stays private, because it contains cloned voices. Anyone can rebuild
> it from the public sources below with `fakes/indian.py` or `notebooks/make_indian_voices_kaggle.ipynb`.

## Contents

1,440 real and 1,442 fake clips from 64 named speakers, plus Hindi, where the speakers are unknown.

| Language | Speakers (train / val / test) | Real | Fake: kNN-VC | Fake: OpenVoice V2 | Fake: Chatterbox (test only) |
|---|---|--:|--:|--:|--:|
| Marathi (all women) | 5 / 1 / 3 | 189 | 81 | 81 | 27 |
| Tamil | 9 / 1 / 4 | 288 | 126 | 126 | 36 |
| Telugu | 9 / 1 / 4 | 288 | 126 | 126 | 36 |
| Gujarati | 9 / 1 / 4 | 286 | 126 | 126 | 36 |
| Bengali | 4 / 1 / 2 | 144 | 63 | 63 | 18 |
| Hindi | unknown, all in test | 119 | 40 | 40 | 39 |
| Indian English | 3 / 1 / 2 | 126 | 54 | 54 | 18 |
| **All** | 39 / 6 / 19 + Hindi | **1,440** | **616** | **616** | **210** |

The test part has 630 real and 632 fake clips.

## Second set (January 2027)

Made to fix three weak spots of the first set: only 2 Indian English test speakers, fakes that were mostly voice
conversion, and no test on a collection that training never saw. Built by `fakes/indian_more.py` on Kaggle (private
output), split by speaker with `splits/indian_more.csv`, committed before training. Speakers shared with the first set
keep their split.

<!-- indian-more:start (scripts/weakspots_docs.py) -->
| Collection | Split | Speakers | Real | Fake |
|---|---|---|---|---|
| Speech Accent Archive (Indian English) | train | 22 | 66 | 88 |
| Speech Accent Archive (Indian English) | val | 6 | 18 | 24 |
| Speech Accent Archive (Indian English) | test | 30 | 90 | 240 |
| L2-ARCTIC (Indian English) | test | 4 | 100 | 128 |
| FLEURS (6 languages) | test | languages: 6 | 360 | 159 |
| OpenSLR speakers of the first set | train | 36 | 0 | 72 |
| OpenSLR speakers of the first set | test | 17 | 0 | 170 |
| MMS stock voices | train | 3 | 0 | 180 |
| MMS stock voices | test | 3 | 0 | 90 |

| Tool | Train | Val | Test |
|---|---|---|---|
| knnvc | 22 | 6 | 152 |
| openvoice | 22 | 6 | 152 |
| xtts | 116 | 12 | 165 |
| mms | 180 | 0 | 90 |
| chatterbox | 0 | 0 | 92 |
| piper | 0 | 0 | 136 |

1,785 clips from 127 speakers or voices. Chatterbox and Piper fakes, FLEURS and L2-ARCTIC are test only.
<!-- indian-more:end -->

| Source | Use | Licence |
|---|---|---|
| [Speech Accent Archive](https://www.kaggle.com/datasets/rtatman/speech-accent-archive), speakers born in India | real Indian English; each reading cut into 4 parts, the longest is the voice sample | CC BY-NC-SA 4.0 |
| [L2-ARCTIC](https://psi.engr.tamu.edu/l2-arctic-corpus/), 4 Hindi-speaking speakers | real Indian English, test only | CC BY-NC 4.0 |
| [FLEURS](https://huggingface.co/datasets/google/fleurs) dev, mr ta te gu bn hi | real, held out completely | CC BY 4.0 |
| [XTTS-v2](https://huggingface.co/coqui/XTTS-v2) | cloned English and Hindi | Coqui Public Model Licence (non-commercial) |
| [MMS-TTS](https://huggingface.co/facebook/mms-tts-hin) | text-to-speech in its own voices | CC BY-NC 4.0 |
| [kNN-VC](https://github.com/bshall/knn-vc), [OpenVoice V2](https://github.com/myshell-ai/OpenVoice) | voice conversion | MIT |
| [Chatterbox Multilingual](https://huggingface.co/ResembleAI/chatterbox) | cloned, test only (watermarked) | MIT |
| [Piper](https://github.com/rhasspy/piper) Indian voices | text-to-speech, test only | MIT code; voices from OpenSLR, CC BY-SA 4.0 |

Known problems: FLEURS names no speakers, so its clips can't be grouped by person; the Speech Accent Archive has one
short reading per speaker, so each speaker gives only 3 real clips; some corpus sentences name public figures (only
dataset speakers' voices were cloned); the audio, like the first set's, is not redistributed.

## Sources and licences

| What | Source | Licence |
|---|---|---|
| Real: Marathi, Tamil, Telugu, Gujarati, Bengali | Google's crowdsourced speech, OpenSLR [64](https://www.openslr.org/64/), [65](https://www.openslr.org/65/), [66](https://www.openslr.org/66/), [78](https://www.openslr.org/78/), [37](https://www.openslr.org/37/) | CC BY-SA 4.0 |
| Real: Hindi | [Google FLEURS](https://huggingface.co/datasets/google/fleurs), test part | CC BY 4.0 |
| Real: Indian English | [CMU ARCTIC](http://festvox.org/cmu_arctic/), Indian speakers aup, axb, gka, ksp, rxr, slp | free for any use |
| Reads the sentences for the converted clones | [MMS-TTS](https://huggingface.co/facebook/mms-tts-hin) | CC BY-NC 4.0 |
| Voice conversion | [kNN-VC](https://github.com/bshall/knn-vc) | MIT |
| Voice conversion | [OpenVoice V2](https://github.com/myshell-ai/OpenVoice) | MIT |
| Zero-shot text-to-speech (Hindi, English) and voice conversion (the rest) | [Chatterbox Multilingual](https://huggingface.co/ResembleAI/chatterbox) | MIT |

Because of MMS-TTS, the whole set is for **non-commercial research only**.

**Left out,** because they can't be downloaded without a login: AI4Bharat's Svarah, IndicVoices, Rasa, IndicF5
and Indic Parler-TTS. An ungated copy of IndicF5 exists, but using it would go around the owners' gate.

## How it was made

1. **Speakers** are chosen at random and put in train, val or test before anything is cloned. Nobody is in two.
2. **Clones.** Each fake reads a sentence that is not among that speaker's real clips. MMS-TTS reads it, and a
   converter gives it the speaker's voice, using six reference clips. For Indian English, another Indian speaker's
   recording is converted instead, because an American text-to-speech voice would make the accent a sign of a
   fake.
3. **Chatterbox** only clones test speakers. It watermarks its output, and the code refuses to train on it.
4. **Same processing for all clips:** 16 kHz mono, silence trimmed, same loudness, same band limit, two MP3 passes.

## Known problems

- **Language and recording source are mixed up.** Each language comes from one collection. Differences between
  languages here may be differences between collections, and for version 2 they mostly are (see below).
- **Easy cues are not fully gone.** Length, loudness and energy at high frequencies alone are close to guessing
  (50 to 51%). But a simple classifier with seven such features together tells real from fake 69% of the time.
  Most of that comes from how clips start and end and how high their peaks are.
- **Few test speakers:** 19 named ones, and only 2 each for Bengali and Indian English.
- **Mostly voice conversion.** 1,385 of the fakes start from another voice. Only the 57 Chatterbox clips in Hindi
  and English come straight from text.
- **Read speech,** no conversations and no real phone calls. The clones were not checked by native speakers.
- **Indian English is six people** reading old novels, recorded carefully.

<!-- recordings:start (scripts/build_lab_data.py) -->
| Real voices called fake by v2 | FLEURS, as recorded | FLEURS, processed | OpenSLR, as recorded | OpenSLR, processed |
|---|--:|--:|--:|--:|
| Marathi | 1.7% [0.3, 8.9] | 1.7% [0.3, 8.9] | 93.3% [84.1, 97.4] | 100.0% [94.0, 100.0] |
| Tamil | 10.0% [4.7, 20.1] | 10.0% [4.7, 20.1] | 43.3% [31.6, 55.9] | 50.0% [37.7, 62.3] |
| Telugu | 11.7% [5.8, 22.2] | 1.7% [0.3, 8.9] | 55.0% [42.5, 66.9] | 80.0% [68.2, 88.2] |
| Gujarati | 0.0% [0.0, 6.0] | 0.0% [0.0, 6.0] | 43.3% [31.6, 55.9] | 66.7% [54.1, 77.3] |
| Bengali | 11.7% [5.8, 22.2] | 5.0% [1.7, 13.7] | 37.0% [25.4, 50.4] | 68.5% [55.3, 79.3] |
<!-- recordings:end -->

Version 3 trained on the training speakers of this set, and calls few real voices fake in either collection. It is an
experiment and not on the website:

<!-- recordings-v3:start (scripts/build_lab_data.py) -->
| Real voices called fake by v3 | FLEURS, as recorded | FLEURS, processed | OpenSLR, as recorded | OpenSLR, processed |
|---|--:|--:|--:|--:|
| Marathi | 1.7% [0.3, 8.9] | 1.7% [0.3, 8.9] | 0.0% [0.0, 6.0] | 5.0% [1.7, 13.7] |
| Tamil | 1.7% [0.3, 8.9] | 1.7% [0.3, 8.9] | 0.0% [0.0, 6.0] | 5.0% [1.7, 13.7] |
| Telugu | 6.7% [2.6, 15.9] | 5.0% [1.7, 13.7] | 0.0% [0.0, 6.0] | 0.0% [0.0, 6.0] |
| Gujarati | 0.0% [0.0, 6.0] | 0.0% [0.0, 6.0] | 3.3% [0.9, 11.4] | 8.3% [3.6, 18.1] |
| Bengali | 3.3% [0.9, 11.4] | 5.0% [1.7, 13.7] | 0.0% [0.0, 6.6] | 0.0% [0.0, 6.6] |
<!-- recordings-v3:end -->

By collection. FLEURS Hindi is only in the test part, so it is the one source that version 3 had never seen:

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


FLEURS clips are not part of the set, except in Hindi. They show that version 2 has no general problem with
these languages, but with the OpenSLR recordings.

## Consent and use

Only speakers of public research datasets were cloned. They recorded for public release, but did not agree to
being cloned one by one. That is why the audio stays private and is never played on the website.
