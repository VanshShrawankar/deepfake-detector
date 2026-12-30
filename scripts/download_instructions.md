# Getting the real datasets

None of this is needed for the dummy pipeline. Audio goes under `data/raw/`, which
is git-ignored. If you keep it elsewhere, change the `root` entries in
`configs/base.yaml` or pass e.g. `--set data.datasets.in_the_wild.root=/path`.

Check each licence before redistributing anything, including demo clips.

## 1. ASVspoof 2019 LA (training, dev, in-domain test)

1. Open <https://datashare.ed.ac.uk/handle/10283/3336> and download `LA.zip` (about 7 GB).
2. `unzip LA.zip -d data/raw/`

Expected layout:

```
data/raw/LA/
  ASVspoof2019_LA_train/flac/LA_T_*.flac
  ASVspoof2019_LA_dev/flac/LA_D_*.flac
  ASVspoof2019_LA_eval/flac/LA_E_*.flac
  ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.{train.trn,dev.trl,eval.trl}.txt
  ASVspoof2019_LA_asv_scores/ASVspoof2019.LA.asv.eval.gi.trl.scores.txt   # for min t-DCF
```

## 2. In-the-Wild (cross-dataset test; version 2 also trains on part of it)

About 8.2 GB, linked from <https://deepfake-total.com/in_the_wild>. Direct download:

```bash
curl -L -o data/raw/itw.zip \
  https://huggingface.co/datasets/mueller91/In-The-Wild/resolve/main/release_in_the_wild.zip
unzip data/raw/itw.zip -d data/raw/
```

Expected layout: `data/raw/release_in_the_wild/meta.csv` next to `0.wav, 1.wav, ...`

Version 2 trains on 33 of its 54 speakers and tests on 16 others, listed in `splits/in_the_wild.csv`.

## 3. WaveFake + LJSpeech (cross-dataset test only)

WaveFake contains only fakes. The matching real speech is LJSpeech.

1. Download the generated audio archive from <https://zenodo.org/records/5642694>
   (large; check free disk space first).
2. Unzip it so the vocoder folders sit in `data/raw/generated_audio/`
   (`ljspeech_melgan/`, `ljspeech_hifiGAN/`, ...).
3. Get LJSpeech (2.7 GB):

```bash
curl -L -o data/raw/LJSpeech-1.1.tar.bz2 \
  https://data.keithito.com/data/speech/LJSpeech-1.1.tar.bz2
tar -xjf data/raw/LJSpeech-1.1.tar.bz2 -C data/raw/
```

The config only includes `ljspeech_*` folders. The Japanese `jsut_*` folders need
JSUT as their real counterpart; mixing them with LJSpeech reals would let a model
separate the classes by language or speaker instead of by spoofing.

## 4. Your own fakes (optional, version 2)

Put them in `data/raw/generated_fakes/`. See "Version 2" in the [README](../README.md#version-2) for
the layout. `notebooks/make_fakes_kaggle.ipynb` can make a set for you. Only clone the voices of people who agreed to it.

## Check that everything is found

```bash
python -m scripts.check_data --config configs/base.yaml
python -m scripts.check_data --config configs/main_wav2vec2_v2.yaml   # for version 2
```
