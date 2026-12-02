# Changelog

## 2026-12 — Portfolio release (AI-assisted rebuild)
Made with AI assistance (Claude).
- New pipeline: frozen YAMNet embeddings (mean+max pooled) + StandardScaler + L2 logistic regression.
- Evaluation on the 5 official folds, with `C` tuned by an inner leave-one-fold-out search on the training folds only. Result: **86.1% ± 1.8%** accuracy, macro-F1 0.861.
- Pickle-free model format (`.npz`) and a Streamlit app (`app.py`).
- 8 tests, including a check that the official folds do not leak same-recording clips, plus CI.
- **Not carried over:**
  - the starter repo's `.hdf5` checkpoints and its "0.85 accuracy" claim (third-party, different protocol);
  - the course notebook's ensemble figure (evaluated on clips some members had trained on);
  - the dataset files (CC BY-NC).

## 2025 — Original course project (own work, built on a third-party starter)
- Course notebook (kept private because its starter code is unlicensed): EDA, mel-spectrogram features, augmentation, CNN with L1/L2 regularisation, 5-fold CV (5 epochs per fold: 18.0% ± 4.2%), YAMNet fine-tuning on one split (50.8%), model registry and deployment notes.
