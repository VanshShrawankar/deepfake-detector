# Deepfake Detector progress

## Build
- [x] 1. Repo skeleton, requirements, dummy data generator, README, PROGRESS.md
- [x] 2. Dataset adapters and dataloaders
- [x] 3. Baseline model and main (wav2vec 2.0) model
- [x] 4. Training loop
- [x] 5. Metrics and evaluation
- [x] 6. Cross-dataset harness
- [x] 7. Robustness harness
- [x] 8. Explainability module
- [x] 9. Gradio demo
- [x] 10. Final README and empty results table

- [x] 11. Resumable training, protection of existing runs, progress logging
- [x] 12. Website (`web/`) and API (`api/`), working in mock mode
- [x] 13. Kaggle notebook that tests a trained run (`notebooks/test_kaggle.ipynb`)
- [x] 14. Version 2: augmentation, more datasets split by speaker, cutoff with an "unsure" band,
      before/after comparison and its notebook (`notebooks/train_v2_kaggle.ipynb`)
- [x] 15. Notebook that builds a set of modern cloned voices (`notebooks/make_fakes_kaggle.ipynb`)
- [x] 16. The website runs the model in the visitor's browser: ONNX export with an EER check, model
      publisher and card, timeline of scores (`scripts/export_web_model.py`, `web/`)
- [x] 17. New website: second-by-second timeline, samples, results and cutoff explorers, research page
- [x] 18. `make finalize`: from version 2's Kaggle download to the live site
- [x] 19. README, report, model card and interview notes
- [x] 20. Indian Voices set (`fakes/indian.py`), version 2 tested on it, attack lab (`eval/attack.py`)
- [x] 21. Version 3 prepared: adversarial training, config, notebooks, terminal launcher and the rule for
      replacing version 2 (`eval/gate.py`)

## Pending (needs the real corpora)
- [x] Download ASVspoof 2019 LA and check it
- [x] Trial of both models on 2,000 clips
- [ ] Train `baseline_lfcc` and `main_wav2vec2` on the full data
- [x] Train `main_wav2vec2_finetune` (version 1) on Kaggle and test it on In-the-Wild and robustness
- [ ] Compare it with the frozen model
- [x] Train `main_wav2vec2_v2` on Kaggle and compare it with version 1
- [ ] Download In-the-Wild and WaveFake + LJSpeech; run `scripts/check_data.py`
- [x] Run `make finalize` with version 2: exported, published and live
- [x] Export and publish version 1, deploy the website (not announced until version 2)
- [x] Train version 3 on Kaggle and apply the rule: it failed on In-the-Wild, so version 2 stays live
- [x] Build the Indian set, test version 2 on it and attack it with 500 real and 500 fake clips on Kaggle
- [x] Run the stronger (EOT) attack at all four levels on both versions (about 30 clips each)
- [ ] Test on a new collection that no version has trained on
- [ ] Go public: `make go-public`
- [ ] Test the website in Safari, also on an iPhone
- [x] Fill in the website's results for version 1 and the LinkedIn link
- [ ] Fine-tune XLS-R on a cloud GPU (`main_xlsr_finetune`; not run yet)

## Ideas for later
- [ ] AASIST back-end
- [ ] Real background noise (e.g. MUSAN) in the robustness harness
