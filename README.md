# ML-Based Predictive Maintenance & Anomaly Detection on Turbofan Engine Sensor Data

Unsupervised anomaly detection for early degradation detection in aircraft turbofan engines, benchmarking five methods — a statistical distance baseline, PCA reconstruction, Isolation Forest, One-Class SVM, and a PyTorch autoencoder — on the NASA C-MAPSS FD001 dataset.

## Overview

This project evaluates whether unsupervised anomaly detection models, trained **only on sensor readings from healthy engine operation**, can flag the onset of degradation in turbofan engines before end-of-life. Each model learns a notion of "normal" behavior from early-life (healthy) cycles and scores later cycles by how far they deviate from that learned baseline. Detections are evaluated both at the individual-observation level and at the engine level (whether sustained degradation is caught before the engine's final recorded cycle), along with how many cycles of advance warning ("lead time") each method provides.

Five approaches are implemented and compared under an identical evaluation protocol:

1. Statistical distance baseline (Euclidean distance in standardized sensor space)
2. PCA reconstruction error
3. Isolation Forest
4. One-Class SVM
5. PyTorch autoencoder (reconstruction error)

## Problem Statement

Unplanned engine failure is costly and safety-critical. The goal is to detect the onset of degradation in a turbofan engine as early as possible using only sensor telemetry, **without labeled failure data and without predicting Remaining Useful Life (RUL) directly**. This is framed as an unsupervised anomaly detection problem: models are trained exclusively on data from engines' healthy operating regime, then used to flag cycles that deviate from that learned normal behavior as engine health degrades. All experiments in this notebook are conducted on the same 100 engines used for training — the results reported here characterize model behavior on this training population and are **not evidence of generalization to unseen engines**.

## Dataset

- **Source:** NASA C-MAPSS (Commercial Modular Aero-Propulsion System Simulation) turbofan degradation dataset, subset **FD001** (`train_FD001.txt`)
- **Engines:** 100 unique engine units
- **Observations:** 20,631 total rows (one row per engine per operating cycle)
- **Raw columns:** `engine_id`, `cycle`, 3 operating-condition settings, and 21 sensor readings (26 columns total)
- **Cycles per engine:** ranges from 128 to 362, mean ≈ 206 cycles
- **Missing values:** none

### Sensor selection

Of the 21 raw sensors, 6 (`sensor_1`, `sensor_5`, `sensor_10`, `sensor_16`, `sensor_18`, `sensor_19`) were found to be near-constant (standard deviation below `1e-6`) and were dropped as uninformative. The remaining **15 sensors** were used as model features:

```
sensor_2, sensor_3, sensor_4, sensor_6, sensor_7, sensor_8, sensor_9,
sensor_11, sensor_12, sensor_13, sensor_14, sensor_15, sensor_17,
sensor_20, sensor_21
```

### Healthy / degradation split

Remaining Useful Life (RUL) was computed for every row as `RUL = max_cycle(engine) - cycle`. Observations were then split using an RUL threshold of 100 cycles:

| Segment | Definition | Observations | Share |
|---|---|---|---|
| Healthy | RUL ≥ 100 | 10,631 | 51.53% |
| Degradation | RUL < 100 | 10,000 | 48.47% |

The healthy segment is used to fit each model's notion of "normal." The degradation segment is held out purely for evaluation and is never used for fitting.

## Methodology and Preprocessing

1. **Feature scaling:** A `StandardScaler` was fit **only on the healthy segment** and applied to both the healthy and degradation feature matrices, so no information from the degradation region leaks into the normalization.
2. **Model fitting:** Every anomaly-detection model is trained/fit using only the standardized healthy data (`X_healthy_scaled`).
3. **Scoring:** Each model produces a continuous anomaly score per observation (higher = more anomalous) for both the healthy and degradation sets.
4. **Thresholding:** An operating threshold is set at the **99th percentile of each model's healthy-data scores**. Any observation scoring above this threshold is flagged as anomalous. This keeps the expected false-positive rate on healthy data near 1% by construction.
5. **Sustained detection:** To reduce single-cycle noise, an engine is only considered to have a genuine detection once **3 consecutive cycles** are flagged as anomalous (a rolling window of size 3 over the binary anomaly flags). The first cycle of that 3-cycle run marks the detection point.
6. **Lead time:** For each engine, lead time is computed as `failure_cycle - first_sustained_anomaly_cycle`, i.e., how many cycles before the engine's final recorded cycle the sustained anomaly was first detected. Engines with no sustained 3-cycle run are marked as not detected.

## Anomaly Detection Approaches

### 1. Statistical baseline
Anomaly score is the Euclidean (L2) norm of each standardized observation — its distance from the healthy-data center (the origin, post-standardization). No fitting beyond the scaler is required.

### 2. PCA reconstruction
`sklearn.decomposition.PCA` fit on healthy data with `n_components=0.95` (retain enough components to explain 95% of variance). This retained **13 components**, explaining **96.83%** of variance in the healthy data. The anomaly score is the mean squared reconstruction error between each standardized observation and its PCA-reconstructed version.

### 3. Isolation Forest
`sklearn.ensemble.IsolationForest` with `n_estimators=200`, `contamination="auto"`, `random_state=42`, fit on healthy data only. The anomaly score is the negated `decision_function` output (so higher = more anomalous).

### 4. One-Class SVM
`sklearn.svm.OneClassSVM` with `kernel="rbf"`, `gamma="scale"`, `nu=0.01`, fit on healthy data only. The anomaly score is the negated `decision_function` output.

### 5. PyTorch Autoencoder
A fully-connected autoencoder implemented in PyTorch, trained only on healthy data:

- **Architecture:** Encoder `15 → 10 → 5` (ReLU activations) / Decoder `5 → 10 → 15` (ReLU between hidden layers, linear output)
- **Loss:** MSE reconstruction loss
- **Optimizer:** Adam, learning rate `0.001`
- **Training:** 50 epochs, batch size 128, run on GPU (Tesla T4)
- **Final training loss:** 0.286178 (epoch 50)
- **Anomaly score:** per-observation mean squared reconstruction error

## Evaluation Methodology

Each model is evaluated under an identical protocol:

- **Threshold:** 99th percentile of the model's anomaly scores on healthy data (≈1% healthy false-positive rate by construction).
- **Observation-level metrics:** Precision, Recall, F1, and PR-AUC computed by treating every degradation-segment row as a positive ("anomalous") label and every healthy-segment row as a negative, using the model's binary flag (for Precision/Recall/F1) and continuous score (for PR-AUC).
- **False-positive rate (FPR):** share of healthy observations incorrectly flagged as anomalous.
- **Engine-level detection:** for each of the 100 engines, whether the model produced a **sustained 3-consecutive-cycle** anomaly flag at any point in that engine's run. Engine-level detection rate is the percentage of the 100 engines for which this occurred.
- **Lead time:** cycles between the first sustained detection and the engine's final recorded cycle, summarized per model as mean/median across the engines that were detected.

**Note on interpretation:** Observation-level recall and engine-level detection rate answer different questions. Observation-level recall measures what fraction of *individual degraded cycles* were flagged; engine-level detection measures whether *each engine* triggered a sustained alarm at least once before its last recorded cycle. A model can have modest observation-level recall while still detecting nearly every engine, because sustained detection only requires one qualifying 3-cycle run per engine, typically occurring as degradation deepens near end-of-life.

## Model Comparison

| Model | Precision | Recall | F1 | PR-AUC | False-Positive Rate | Engine-Level Detection Rate | Median Lead Time (cycles) |
|---|---|---|---|---|---|---|---|
| Statistical baseline | 0.9771 | 0.4558 | 0.6216 | 0.8639 | 1.01% | 100.0% | 43.0 |
| PCA reconstruction | 0.6109 | 0.0168 | 0.0327 | 0.5165 | 1.01% | 3.0% | 5.0 |
| Isolation Forest | 0.9795 | 0.5110 | 0.6716 | **0.8802** | 1.01% | 100.0% | 47.0 |
| **One-Class SVM** | **0.9811** | **0.5542** | **0.7083** | 0.8711 | 1.01% | 100.0% | **54.0** |
| Autoencoder | 0.9681 | 0.3243 | 0.4858 | 0.7650 | 1.01% | 100.0% | 29.5 |

*Precision/Recall/F1 are observation-level metrics computed on the degradation segment; PR-AUC is computed over healthy + degradation scores; false-positive rate is measured on the healthy segment; engine-level detection rate and median lead time are computed per-engine with the 3-consecutive-cycle sustained-detection rule described above.*

### One-Class SVM — best-performing model

- Precision: **98.11%**
- Recall: **55.42%**
- F1: **0.7083**
- PR-AUC: **0.8711**
- False-positive rate: **1.01%**
- Engine-level detection rate: **100%** (all 100 engines)
- Median lead time: **54 cycles**

### Threshold sensitivity (One-Class SVM vs. Isolation Forest)

The notebook also sweeps the healthy-score threshold percentile (95th–99.5th) for both Isolation Forest and One-Class SVM:

| Percentile | IF Precision | IF Recall | IF F1 | IF FPR | SVM Precision | SVM Recall | SVM F1 | SVM FPR |
|---|---|---|---|---|---|---|---|---|
| 95.0 | 0.9196 | 0.6085 | 0.7324 | 5.00% | 0.9207 | 0.6174 | 0.7391 | 5.00% |
| 97.0 | 0.9470 | 0.5695 | 0.7113 | 3.00% | 0.9484 | 0.5864 | 0.7247 | 3.00% |
| 98.0 | 0.9626 | 0.5482 | 0.6986 | 2.00% | 0.9636 | 0.5638 | 0.7114 | 2.00% |
| 99.0 | 0.9795 | 0.5110 | 0.6716 | 1.01% | 0.9811 | 0.5542 | 0.7083 | 1.01% |
| 99.5 | 0.9887 | 0.4743 | 0.6411 | 0.51% | 0.9903 | 0.5493 | 0.7066 | 0.51% |

Lowering the threshold percentile trades false positives for detection recall and lead time (e.g., at the 95th percentile, One-Class SVM's engine-level median lead time rises to 58 cycles, at the cost of a 5% healthy false-positive rate).

## Key Findings and Interpretation

- **One-Class SVM achieved the best overall balance**, with the highest F1 score (0.7083) and the longest median engine-level lead time (54 cycles) among all five methods, at a 1.01% healthy false-positive rate.
- **Isolation Forest achieved the highest PR-AUC (0.8802)**, narrowly ahead of One-Class SVM (0.8711), indicating slightly better score separation across the full range of thresholds even though its default-threshold F1 and lead time were lower than the SVM's.
- **PCA reconstruction performed poorly**, with only 1.68% observation-level recall and a 3% engine-level detection rate — degradation in this dataset is not well captured by linear reconstruction error along the top 95%-variance components.
- **The autoencoder captured nonlinear degradation patterns** (100% engine-level detection) but underperformed the strongest classical methods on precision, recall, F1, and PR-AUC, and had the shortest median lead time (29.5 cycles) among methods with full engine-level detection.
- **Degradation is multivariate**, not driven by a single dominant sensor: a standardized mean-difference (effect size) analysis between healthy and degraded observations found the largest absolute effects for sensor_14, sensor_13, and sensor_8, but all effect sizes were small in absolute terms (≤0.152 standard deviations), consistent with degradation manifesting as a diffuse shift across many sensors rather than a sharp single-sensor signal.
- **There is a clear precision/recall–lead-time trade-off tied to the threshold**: lowering the anomaly threshold (e.g., from the 99th to the 95th percentile of healthy scores) increases recall and lead time but raises the healthy false-positive rate roughly 5×.
- On the One-Class SVM specifically, error analysis of the full dataset showed a 0.52% false-positive rate and a 21.61% false-negative rate at the 99th-percentile threshold, reflecting the conservative operating point chosen to keep false alarms on healthy data low.

## Limitations and Future Improvements

- **No generalization test:** All models were trained and evaluated using healthy/degradation splits drawn from the *same* 100 FD001 engines. This notebook does not evaluate performance on a held-out set of unseen engines (e.g., the FD001 test split), so the reported metrics characterize in-sample behavior only, not generalization.
- **No RUL prediction:** This project performs binary anomaly/degradation detection, not Remaining Useful Life regression. Lead time is derived from a fixed RUL-based healthy/degradation split (RUL = 100) and a rule-based sustained-detection criterion, not a learned RUL estimate.
- **Fixed healthy/degradation boundary:** The RUL = 100 cutoff used to label "healthy" vs. "degradation" observations is a single heuristic threshold rather than a learned or physically derived boundary, and all downstream evaluation is sensitive to this choice.
- **Threshold and window are manually set:** The 99th-percentile threshold and the 3-consecutive-cycle sustained-detection rule are fixed heuristics; the sensitivity sweep shows results change meaningfully with the threshold, but the sweep does not extend to alternative sustained-detection window sizes.
- **PCA and autoencoder underperformance:** Both reconstruction-based methods trailed the classical distance/margin-based methods here; further tuning (e.g., autoencoder capacity, regularization, training length, or PCA component count) was not explored in this notebook.
- **Single dataset subset:** Only FD001 (single operating condition, single fault mode) was used; the other C-MAPSS subsets (FD002–FD004, which include multiple operating conditions and fault modes) were present in the data directory but not used in this analysis.

## Technologies and Libraries Used

- **Language/runtime:** Python 3.12
- **Data handling:** pandas, NumPy
- **Visualization:** Matplotlib
- **Classical ML:** scikit-learn (`StandardScaler`, `PCA`, `IsolationForest`, `OneClassSVM`, `precision_score`, `recall_score`, `f1_score`, `precision_recall_curve`, `auc`, `confusion_matrix`)
- **Deep learning:** PyTorch (custom `nn.Module` autoencoder, `DataLoader`/`TensorDataset`, Adam optimizer, MSE loss)
- **Compute:** Trained on a Tesla T4 GPU (Kaggle environment)
- **Dataset:** NASA C-MAPSS Turbofan Engine Degradation Simulation Dataset, FD001 subset