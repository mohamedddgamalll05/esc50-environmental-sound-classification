# Environmental Sound Classification on ESC-50

Classifies 5-second environmental recordings into 50 classes: dog, rain, siren, chainsaw, crying baby and so on.

**Result: 86.1% ± 1.8% accuracy (macro-F1 0.861) on the 5 official ESC-50 cross-validation folds.** It uses frozen **YAMNet** audio embeddings and a regularised linear classifier.

| Fold | 1 | 2 | 3 | 4 | 5 | **Mean ± sd** |
|---|---|---|---|---|---|---|
| Held-out accuracy | 83.5% | 87.8% | 85.3% | 87.8% | 86.0% | **86.1% ± 1.8%** |

For context, ESC-50's paper reports **81.3% human accuracy**. This repo makes no state-of-the-art claim: fine-tuned audio transformers report more than 95%.

<p align="center"><img src="docs/figures/fold_accuracy.png" width="480" alt="Accuracy per official fold"></p>

## How it works

```mermaid
flowchart LR
    A[5 s clip<br/>resampled to 16 kHz mono] --> B[YAMNet frozen<br/>AudioSet-pretrained CNN]
    B --> C[1024-d embedding<br/>per 0.96 s window]
    C --> D[mean + max pooling<br/>→ 2048-d clip vector]
    D --> E[StandardScaler +<br/>L2 logistic regression]
    E --> F[50-class probabilities]
```

**Evaluation protocol (no leakage):**
- ESC-50 ships 5 folds, and clips cut from the same recording with the same label are kept in one fold (checked in `tests/test_core.py`).
- For each held-out fold, the regularisation strength `C` is chosen by an inner leave-one-fold-out search on the **4 training folds only**.
- The held-out fold is never used for fitting or tuning. The confusion matrix and per-class report use the out-of-fold predictions.

**Hardest classes** (F1): airplane 0.53, washing machine 0.54, helicopter 0.59, mouse click 0.63, water drops 0.68. These are mostly broadband engine and mechanical noise. **Easiest:** church bells 1.00, sheep, dog, rain, siren (all ≥ 0.96). Full report: `results/per_class_report.txt`; confusion matrix: `docs/figures/confusion_matrix_5fold.png`.

## Project history (what changed, and why)

| Version | Approach | Evaluation | Accuracy |
|---|---|---|---|
| Course notebook (original) | Mel-spectrogram CNN from scratch, augmentation, L1/L2 regularisation | Official 5 folds, **5 epochs per fold** (CPU-limited) | 18.0% ± 4.2%: undertrained |
| Course notebook (original) | YAMNet + small dense head | **One** train/validation split, 5 epochs | 50.8% |
| **This repo** | Frozen YAMNet embeddings + logistic regression | Official 5 folds, nested tuning | **86.1% ± 1.8%** |

The original course notebook is **not published here**: it builds on starter code from two public repositories that carry no licence (see Credits). Its 5-model "ensemble" figure is not cited either, because it scored fold models on clips that some of them had been trained on.

## Run it

```bash
pip install -r requirements.txt
python scripts/download_data.py                       # ESC-50, ~600 MB (CC BY-NC; not redistributed here)
python scripts/extract_embeddings.py --esc50-dir data/ESC-50-master   # ~12 min on a laptop CPU; downloads YAMNet once
python scripts/evaluate_folds.py                      # 5-fold CV, figures, exports models/yamnet_logreg.npz
streamlit run app.py                                  # upload a clip, see the top-5 classes
pytest -q
```

The exported classifier is stored as plain arrays (`.npz`, loaded with `allow_pickle=False`), so loading it cannot execute code.

## Limitations
- **It recognises only the 50 ESC-50 classes.** Anything else is forced into one of them, and there is no "unknown" rejection.
- Clips were all 5 s long. Longer audio is pooled over all windows, which blurs multiple events.
- YAMNet is frozen. Fine-tuning it, or using a stronger pretrained model, would likely add accuracy at much higher compute cost.
- Accuracy is reported for ESC-50 recordings (Freesound). Phone microphones and noisy rooms were not tested.

## Credits and licensing
- **Code** (`src/`, `scripts/`, `tests/`, `app.py`): MIT (`LICENSE`).
- **Trained classifier** (`models/yamnet_logreg.npz`): fitted on ESC-50, so treat it as **non-commercial** under the dataset's CC BY-NC 3.0 terms.
- **Dataset:** ESC-50 by K. J. Piczak (2015), **CC BY-NC 3.0**. It is downloaded by the script, not included here. Non-commercial use only.
- **Model:** YAMNet by Google, Apache-2.0, loaded from TensorFlow Hub.
- **Starter code:** the original course notebook drew on [sweat0198/audio_classification_CNN_ESC-50](https://github.com/sweat0198/audio_classification_CNN_ESC-50), itself based on [shibuiwilliam/audio_classification_keras](https://github.com/shibuiwilliam/audio_classification_keras). Neither repository has a licence, so **none of their code is included here**: that notebook stays private.
- The embedding pipeline, evaluation, app and tests were written with AI assistance (Claude). See `CHANGELOG.md`.
