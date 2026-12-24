# Robot Floor Surface Classification from IMU Signals

ENG345 term project – **Team Inertia**.

Can a robot tell what kind of floor it is driving on using only its inertial sensor (IMU)? This project classifies the floor surface from short IMU recordings (CareerCon 2019 – *Help Navigate Robots* data), with a focus on **honest evaluation**: recordings from the same session are almost identical, so models must be validated on *unseen sessions*, not on random splits.

## Table of Contents
- [Dataset](#dataset)
- [Key Findings](#key-findings)
- [Repository Structure](#repository-structure)
- [Method](#method)
- [Results](#results)
- [Getting Started](#getting-started)

## Dataset

**Source:** [Kaggle – CareerCon 2019: Help Navigate Robots](https://www.kaggle.com/c/career-con-2019/data)

Data files are **not stored in this repository**. Download `X_train.csv` and `y_train.csv` and place them in `data/raw/` (the `data/` folder is git-ignored).

### Structure

| File | Shape | Description |
|---|---|---|
| `X_train.csv` | 487,680 × 13 | IMU measurements: `row_id`, `series_id`, `measurement_number` + 10 sensor channels |
| `y_train.csv` | 3,810 × 3 | One row per series: `series_id`, `group_id` (recording session), `surface` (label) |

- **3,810 series**, each with exactly **128 consecutive measurements** (a short time window).
- **10 sensor channels:**
  - Orientation quaternion: `orientation_X/Y/Z/W`
  - Angular velocity: `angular_velocity_X/Y/Z`
  - Linear acceleration: `linear_acceleration_X/Y/Z`
- **73 recording sessions** (`group_id`); every session contains exactly one surface.
- **9 surface classes.**

### Class distribution

| Surface | Series | Sessions | Share |
|---|---:|---:|---:|
| concrete | 779 | 15 | 20.4 % |
| soft_pvc | 732 | 14 | 19.2 % |
| wood | 607 | 12 | 15.9 % |
| tiled | 514 | 9 | 13.5 % |
| fine_concrete | 363 | 7 | 9.5 % |
| hard_tiles_large_space | 308 | 5 | 8.1 % |
| soft_tiles | 297 | 6 | 7.8 % |
| carpet | 189 | 4 | 5.0 % |
| hard_tiles | 21 | 1 | 0.6 % |

![Class distribution](reports/figures/fig1_class_dist.png)

### Data quality (from `01_exploration.ipynb`)
- No missing values, no duplicated rows, every series has 128 rows, no session mixes surfaces.
- **Strong class imbalance** – largest/smallest class ratio is 37.1:1; `hard_tiles` has only 21 series from a single session.
- Acceleration contains rare extreme spikes (≈ 0.15 % of readings beyond the plotted range, e.g. `linear_acceleration_Y` from −121 to +73).
- Surfaces differ in vibration strength (std of vertical acceleration per series, median: `soft_tiles` 0.35 → `hard_tiles_large_space` 4.53), but the distributions overlap heavily.

| Typical vertical acceleration | Vibration strength per surface |
|---|---|
| ![signals](reports/figures/fig2_signals.png) | ![boxplot](reports/figures/fig3_boxplot.png) |

## Key Findings

1. **Random cross-validation is misleading.** Neighbouring series from the same session leak into train and test, inflating accuracy (e.g. Random Forest, simple features: **0.878** random vs **0.414** grouped).
2. **Absolute orientation identifies the session, not the surface.** Adding it boosts random-split accuracy (0.606 → 0.854) but *hurts* grouped accuracy (0.467 → 0.447). It is therefore deliberately excluded from the features.
3. **Engineered features help on unseen sessions**: Random Forest macro-F1 improves from 0.298 (simple) to 0.352 (rich) under `GroupKFold`.
4. Generalising to unseen sessions remains hard (≈ 47 % accuracy vs 15.7 % majority baseline), mainly because of overlapping classes and few sessions per class.

## Repository Structure

```
.
├── notebooks/
│   ├── 01_exploration.ipynb      # EDA: statistics, figures 1–3, data quality
│   ├── 02_preprocessing.ipynb    # Feature engineering, figures 4–5, PCA
│   ├── 03_modeling.ipynb         # Baselines, tuning, feature importance
│   └── 04_session_voting.ipynb   # Majority vote per recording session
├── src/
│   ├── features.py               # Feature extraction functions
│   ├── models.py                 # Model definitions and search spaces
│   └── evaluation.py             # GroupKFold evaluation and nested tuning
├── docs/
│   └── data_dictionary.md        # Description of all columns and features
├── models/saved_models/          # Saved model
├── reports/                      # Result tables and figures
├── data/                         # (git-ignored) raw/ and processed/ data
├── requirements.txt
└── README.md
```

## Method

### Preprocessing
`src/features.py` implements the pipeline:

```
raw rows (128 per series)
  → add_euler_and_magnitudes()   quaternion → roll/pitch/yaw, |gyro|, |acc|
  → extract_features()           one series → one feature dictionary
  → build_feature_table()        all series → one row each
```

### Feature engineering (108 features per series)

| Group | Per channel | Channels | Count |
|---|---|---|---:|
| Statistical | mean, std, min, max, range, skewness, kurtosis | 3 gyro + 3 acc + 2 magnitudes | 56 |
| Variation | jerk (std of successive differences), zero-crossing count | same 8 channels | 16 |
| Frequency (FFT) | dominant frequency, relative low / mid / high band energy | same 8 channels | 32 |
| Orientation variation | std and jerk only | roll, pitch | 4 |

- Frequencies are in cycles/sample (Nyquist = 0.5); bands: low (0–0.1], mid (0.1–0.3], high (0.3–0.5].
- **No absolute orientation** (raw quaternion, yaw, mean roll/pitch) is used – roll/pitch contribute only their variation (with angle unwrapping).
- Undefined values (e.g. skewness of a constant signal) are set to 0.
- Features are standardised and analysed with PCA (36 components keep 95 % of variance; PC1 alone explains 37.6 %).

![PCA variance](reports/figures/fig5_pca_variance.png)

### Evaluation protocol
- **`GroupKFold` (5 folds) by `group_id`** – the primary, leakage-free metric (test sessions are never seen in training).
- `StratifiedKFold` (random split) – reported only to demonstrate the leakage effect.
- Metrics: accuracy and **macro-F1** (important due to class imbalance).
- Models: Dummy (most frequent), Logistic Regression (with `StandardScaler`), Random Forest (300 trees, `class_weight="balanced"`). Random state fixed at 42.
- "Simple" features = mean/std/min/max of each raw channel (40 features); "rich" = the 108 engineered features.

## Results

From [`reports/table3_results.csv`](reports/table3_results.csv):

| Model | Features | Split | Accuracy | Macro-F1 |
|---|---|---|---:|---:|
| Dummy | simple | group | 0.157 | 0.040 |
| LogReg | simple | group | 0.341 | 0.246 |
| RandomForest | simple | group | 0.414 | 0.298 |
| LogReg | rich | group | 0.426 | 0.333 |
| **RandomForest** | **rich** | **group** | **0.472** | **0.352** |
| RandomForest | simple | random | 0.878 | 0.870 |
| RandomForest | rich | random | 0.614 | 0.519 |

![Random vs group split](reports/figures/fig7_split_compare.png)

### Best model: Random Forest + rich features (GroupKFold)

| Surface | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| carpet | 0.06 | 0.02 | 0.03 | 189 |
| concrete | 0.43 | 0.58 | 0.49 | 779 |
| fine_concrete | 0.07 | 0.02 | 0.03 | 363 |
| hard_tiles | 0.00 | 0.00 | 0.00 | 21 |
| hard_tiles_large_space | 0.52 | 0.40 | 0.45 | 308 |
| soft_pvc | 0.53 | 0.74 | 0.62 | 732 |
| soft_tiles | 0.66 | 0.74 | 0.70 | 297 |
| tiled | 0.33 | 0.32 | 0.33 | 514 |
| wood | 0.56 | 0.48 | 0.52 | 607 |

Full report: [`reports/classification_report.txt`](reports/classification_report.txt).

![Confusion matrix](reports/figures/fig6_confusion.png)

`soft_tiles`, `soft_pvc` and `wood` are recognised best; `carpet`, `fine_concrete` and the extremely rare `hard_tiles` are essentially missed on unseen sessions.

### Session voting

All series of a session share one surface, so their predictions can be combined
by majority vote (Random Forest, mean ± std of 10 GroupKFold splits):

| Prediction for | Accuracy | Macro-F1 |
|---|---:|---:|
| Single series | 0.467 ± 0.011 | 0.374 ± 0.010 |
| Whole session (vote) | 0.615 ± 0.016 | 0.463 ± 0.032 |


## Getting Started

```bash
pip install -r requirements.txt
```

1. Download `X_train.csv` and `y_train.csv` from [Kaggle](https://www.kaggle.com/c/career-con-2019/data) into `data/raw/`.
2. Run the notebooks **in order** from the `notebooks/` directory:
   1. `01_exploration.ipynb` – dataset statistics and figures
   2. `02_preprocessing.ipynb` – builds `data/processed/features.csv` (108 features + `series_id`, `group_id`, `surface`)
   3. `03_modeling.ipynb` – trains/evaluates models, writes `reports/` outputs
   4. `04_session_voting.ipynb` – majority vote per session

To use the feature extraction directly:

```python
import pandas as pd
from src.features import add_euler_and_magnitudes, build_feature_table

X = pd.read_csv("data/raw/X_train.csv")
y = pd.read_csv("data/raw/y_train.csv")
df = add_euler_and_magnitudes(X.merge(y, on="series_id"))
features = build_feature_table(df)   # 3810 rows × (108 features + 3 id columns)
```
