# Echo progress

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

## Pending (needs the real corpora)
- [ ] Download ASVspoof 2019 LA, In-the-Wild, WaveFake + LJSpeech; run `scripts/check_data.py`
- [ ] Train `baseline_lfcc` and `main_wav2vec2`
- [ ] Run the three reports and fill in the README tables
- [ ] Fine-tune XLS-R on a cloud GPU (`main_xlsr_finetune`; not run yet)

## Ideas for later
- [ ] AASIST back-end
- [ ] Codec/noise augmentation in training, compared against the clean-trained model
- [ ] Real background noise (e.g. MUSAN) in the robustness harness
