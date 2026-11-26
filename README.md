# Concatenated 1D-CNN for Speech Emotion Recognition

Re-implementation of T. Mary Little Flower & T. Jaya, *"A novel concatenated
1D-CNN model for speech emotion recognition"*, Biomedical Signal Processing and
Control 93 (2024) 106201, https://doi.org/10.1016/j.bspc.2024.106201.
The authors used MATLAB 2021; this version uses Python, librosa and TensorFlow/Keras.

## Paper specification

**Data** (Sec. 3.1): EMO-DB (535 files, 7 classes, 16 kHz), EMOVO (588, 7, 48 kHz),
SAVEE (480, 7, 44.1 kHz), RAVDESS speech (1440, 8, 48 kHz). Native sampling
rates are kept, with no harmonisation.

**Features** (Sec. 3.2–3.3, 4.1)
- MFCC: framing + Hamming → |FFT|² → mel filter bank → log → DCT
- MFMC: framing + Hamming → |FFT| → mel filter bank → log (no DCT); 20 ms frames, 50 % overlap
- n = 12, 24, 30 coefficients, × 12 statistical functionals → **144 / 288 / 360** inputs

**Model 1 / Model 2** (Fig. 5, Sec. 4.1). The two models are identical; Model 1 takes MFCC and Model 2 takes MFMC.

| Block | Layers |
|---|---|
| 1 | Conv1D 8 filters, k=5, s=1 → BN → ReLU → MaxPool 2, s=2 |
| 2 | Conv1D 16, k=5 → BN → ReLU → MaxPool 2 |
| 3 | Conv1D 32, k=5 → BN → ReLU → MaxPool 2 |
| 4 | Conv1D 62, k=5 → BN → ReLU → MaxPool 2 (Fig. 6 says 64) |
| head | Dropout 0.3 → FC 120 → Dropout 0.2 → FC n_classes → softmax |

**Model 3, concatenated** (Fig. 6, Sec. 3.6/4.2). Two branches, one for MFCC and one for MFMC, each:
4 conv blocks (8/16/32/64) → FC 120 → Dropout 0.5 → FC 60.
The two branches are concatenated (60 + 60 = 120) → FC 30 → Dropout 0.2 → FC 15 → Dropout 0.2 → FC n_classes → softmax.

**Training** (Sec. 4.3, Fig. 7): z-score normalisation, random **70:30** train/test
split, labels encoded alphabetically, softmax cross-entropy, ~100 epochs (Fig. 7h
shows "Epoch 100"; the iteration counts suggest a mini-batch of about 128, which is MATLAB's default).
Optimizer and learning rate are not stated.

**Metrics** (Sec. 4.4): accuracy, per-class precision, recall and F1, confusion matrix, ROC.

### Target accuracies (Table 16)

| Dataset | n | Model 1 MFCC | Model 2 MFMC | Model 3 Concat |
|---|---|---|---|---|
| EMO-DB | 12 / 24 / 30 | 80.0 / 86.2 / 88.1 | 92.5 / 91.2 / 93.8 | 92.5 / 94.4 / **95.6** |
| EMOVO | 12 / 24 / 30 | 76.7 / 87.5 / 87.5 | 96.6 / 97.2 / 98.3 | 94.9 / 97.2 / **99.4** |
| SAVEE | 12 / 24 / 30 | 67.4 / 75.0 / 74.3 | 81.2 / 86.8 / 90.3 | 87.5 / **91.7** / 91.0 |
| RAVDESS | 12 / 24 / 30 | 91.9 / 97.7 / 96.3 | 96.8 / 97.2 / 97.5 | 95.6 / **98.1** / 97.0 |

### Gaps and inconsistencies in the paper
- Only 3 of the 12 statistics are named (mean, std, variance). We add min, max,
  range, median, skewness, kurtosis, 25th/75th percentiles and IQR.
- The number of mel bands for MFCC is not stated; we use 40.
- The 4th conv layer has 62 filters in the text and Fig. 5 but 64 in Fig. 6.
- The optimizer, learning rate, batch size and random seed are not given.
- The conclusion says the method is "speaker-independent", but the split is a random
  70:30 split, so the same speakers appear in both train and test. This probably inflates accuracy.
- The paper reports one split only, with no cross-validation and no variance.

## Our results with the paper's protocol (mean of 5 random 70:30 splits)

| Dataset | n | Model 1 MFCC | Model 2 MFMC | Model 3 Concat | Paper M3 |
|---|---|---|---|---|---|
| EMO-DB | 12 / 24 / 30 | 56.0 / 61.2 / 63.9 | 55.7 / 66.3 / 64.5 | 58.1 / 67.2 / 63.6 | 92.5 / 94.4 / 95.6 |
| EMOVO | 12 / 24 / 30 | 48.4 / 58.2 / 59.8 | 57.1 / 59.2 / 64.4 | 53.3 / 58.0 / 61.9 | 94.9 / 97.2 / 99.4 |
| SAVEE | 12 / 24 / 30 | 45.0 / 50.8 / 55.3 | 46.1 / 49.4 / 51.2 | 47.9 / 56.0 / 59.4 | 87.5 / 91.7 / 91.0 |
| RAVDESS | 12 / 24 / 30 | 44.6 / 51.9 / 50.4 | 47.8 / 55.2 / 56.4 | 44.5 / 51.9 / 49.6 | 95.6 / 98.1 / 97.0 |

Training accuracy is about 95–100 % for every model, so all three overfit. Changing the unstated
settings (SGDM + L2, 'same' padding) does not close the gap (EMO-DB n=30: 61–68 %). An RBF-SVM on
the same features gets 60–79 %, close to Ancilin & Milton's published MFMC+SVM numbers, which suggests
the features are correct. Figures are in `results/figures/` (`python src/evaluate.py`).

## Day 4: improvements and speaker-independent evaluation (Model 3, n = 30)

| Test accuracy % | EMO-DB | EMOVO | SAVEE | RAVDESS |
|---|---|---|---|---|
| Paper (Table 16) | 95.6 | 99.4 | 91.0 | 97.0 |
| Ours, paper protocol | 63.6 | 61.9 | 59.4 | 49.6 |
| + early stopping (15 % val), L2 1e-3, input noise | 64.2 | 47.3 | 51.5 | 45.1 |
| + white-noise augmentation (SNR 10–30 dB, train only) | 62.0 | 43.8 | 52.2 | 46.3 |
| Unseen speakers, paper protocol | 55.0 | 25.6 | 37.5 | 37.5 |
| Unseen speakers, improved + aug. | 55.6 | 21.5 | 36.2 | 36.1 |
| SVM (MFCC+MFMC), random split | 78.6 | 80.5 | 73.8 | 74.4 |
| SVM (MFCC+MFMC), unseen speakers | 60.9 | 28.1 | 40.8 | 46.8 |

The improvements do not close the gap: with about 300–400 training clips, holding out validation data costs
more than regularisation gains. Holding out whole speakers (GroupKFold) drops every model by 8–40 points,
which shows that the paper's random split inflates accuracy. Full table: `results/final_table.csv`;
figure: `results/figures/final_comparison.png`. Re-run everything with `run_day4.ps1`.

## Four-day plan

| Day | Work |
|---|---|
| 1 | Environment, datasets, MFCC + MFMC extraction → 144/288/360-dim vectors |
| 2 | Model 1 + Model 2, training/evaluation pipeline, reproduce Table 16 columns 1–2 |
| 3 | Model 3 (concatenated), full grid of 3 models × 4 datasets × 3 n, per-class tables, confusion matrices, ROC, curves |
| 4 | Improvements (speaker-independent split, k-fold, noise augmentation, …), paper vs ours comparison, slides |

## Usage

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe src\download_data.py      # all four datasets, no login needed
.\.venv\Scripts\python.exe src\datasets.py           # class counts
.\.venv\Scripts\python.exe src\extract_features.py   # data/features/<dataset>_<n>.npz
```

### Training (Day 2+)

```powershell
.\.venv\Scripts\python.exe src\train.py --models m1 m2      # Model 1 + Model 2, all datasets, 5 seeds
.\.venv\Scripts\python.exe src\train.py --models m3         # concatenated Model 3
.\.venv\Scripts\python.exe src\summarize.py                 # ours vs Table 16 -> results/summary.csv
```

Protocol: z-score normalisation fitted on the training part only, stratified random 70:30 split,
Adam (lr 1e-3), batch 128, 100 epochs, test accuracy of the final network.
Each configuration is repeated over 5 random splits (seeds 0–4) and reported as mean ± std
and best. The paper reports a single split. `train.py` resumes where it stopped.

Sources: RAVDESS from Zenodo, EMO-DB from the official site, EMOVO from a Google
Drive copy (the one used by the Hugging Face loader `confit/emovo`), and SAVEE from
the Hugging Face mirror `hughlan1214/SER`. All copies are the full originals
(588 and 480 files at 48 kHz and 44.1 kHz).
