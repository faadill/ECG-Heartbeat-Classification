# ❤️ ECG Heartbeat Classification with Deep Learning

Design, training, and benchmarking of deep learning models to classify heartbeat abnormalities from raw ECG signals — built as part of my MSc Data Science coursework at Northumbria University, and restructured here as a standalone project.

## 📌 Overview

Electrocardiograms (ECGs) are used to detect abnormal heart rhythms, but manual interpretation is time-consuming and requires skilled clinicians. This project builds a **1D Convolutional Neural Network (CNN)** that automatically classifies heartbeat signals, and benchmarks it against a **Random Forest** and an **LSTM** model to evaluate whether deep learning actually earns its extra complexity on this task.

Two public ECG datasets (via Kaggle) were used:

- **MIT-BIH Arrhythmia Dataset** — 5-class heartbeat classification (Normal, Supraventricular, Ventricular, Fusion, Unclassifiable)
- **PTB Diagnostic ECG Database** — binary classification (Normal vs Abnormal)

## 🎯 Objectives

- Explore and understand the structure and class balance of raw ECG signal data
- Preprocess and rebalance heavily imbalanced classes (SMOTE + undersampling)
- Design a 1D CNN suited to fixed-length time-series signal classification
- Tune hyperparameters and evaluate generalisation on unseen test data
- Benchmark the CNN against Random Forest and LSTM baselines
- Critically assess where the model struggles and why

## 🧠 Approach

**1. Exploratory Data Analysis**
- MIT-BIH: 87,554 training / 21,892 test samples, 187 signal timesteps per beat, heavily imbalanced (**82.8%** of samples are the Normal class)
- PTB: 14,552 samples, imbalanced Normal (27.8%) vs Abnormal (72.2%)
- No missing values in either dataset
- Visualised average signal shape and amplitude heatmaps per class to confirm each class has a distinguishable waveform pattern

**2. Preprocessing**
- Stratified train/validation split to preserve class ratios
- Class imbalance corrected using a combination of **undersampling** (majority Normal class) and **SMOTE** (minority classes), balancing all 5 classes to 75,000 samples each
- Signals reshaped to `(samples, timesteps, channels)` for 1D CNN input

**3. Model Design**
- 1D CNN with stacked Conv1D → BatchNorm → MaxPooling blocks, scaling filters from 64 → 128 → 256 to progressively learn deeper waveform features (QRS complex, P-wave, T-wave)
- Global Average Pooling to reduce overfitting, followed by Dense layers with **L2 regularisation** and **Dropout**
- Softmax output layer for multi-class probability distribution
- Trained with early stopping, learning-rate reduction on plateau, and model checkpointing

**4. Hyperparameter Tuning**
- Grid search over filters, learning rate, and dropout
- Best configuration: `filters=128, learning_rate=0.001, dropout=0.3`

**5. Benchmarking**
- Same MIT-BIH dataset used to train and evaluate a Random Forest and an LSTM model for fair comparison

## 📊 Results

### MIT-BIH (5-class classification)

| Metric | CNN (final) |
|---|---|
| Test Accuracy | **97.9%** |
| Test Loss | 7% |
| Macro F1 | 90% |
| Macro AUC (ROC) | 99% |

The model classified **Normal, Ventricular, and Unclassifiable** classes very reliably. It struggled more with **Fusion** and **Supraventricular** beats — likely due to their smaller sample sizes and overlapping signal characteristics with other classes.

### PTB (binary classification)

| Metric | CNN |
|---|---|
| Accuracy | 96% |
| AUC | 0.99 |

### Benchmark comparison (MIT-BIH)

| Model | Accuracy | Macro AUC | Notes |
|---|---|---|---|
| **1D CNN** | **97.9%** | **99%** | Best overall — highest F1 across classes |
| Random Forest | 97% | 99% | Very close to CNN on accuracy/AUC, but lower F1 |
| LSTM | 72% | 87% | Underperformed relative to CNN and RF on this task |

**Takeaway:** the CNN outperformed both baselines, particularly on F1 score, confirming that convolutional architectures are well suited to fixed-length physiological time-series signals like ECG beats.

## 🖼️ Visualisations

| | |
|---|---|
| ![MIT-BIH class distribution](images/class_distribution_mitbih_0.png) | ![PTB class distribution](images/class_distribution_ptb_0.png) |
| ![Average signal shape per class](images/avg_signal_shape_per_class_0.png) | ![Signal amplitude heatmap](images/heatmap_signal_amplitude_0.png) |
| ![Training curves](images/final_model_training_curves_1.png) | ![Confusion matrix](images/confusion_matrix_0.png) |
| ![ROC-AUC curves](images/roc_auc_curves_1.png) | ![Model comparison](images/model_comparison_1.png) |

## ⚠️ Challenges & Limitations

- Class imbalance was the biggest obstacle — a naive SMOTE-only approach wasn't effective; a combined undersampling + SMOTE strategy worked better
- Training the CNN on ~375,000 balanced samples required GPU acceleration
- Performance on minority classes (Fusion, Supraventricular) remained the weakest point, highlighting that data availability — not just model architecture — is a limiting factor in medical signal classification

## 🛠️ How to Reproduce

The notebook was built and run in **Google Colab** with data mounted from Google Drive.

```
pip install tensorflow scikit-learn imbalanced-learn pandas numpy matplotlib seaborn
```

Datasets: [MIT-BIH Arrhythmia Dataset](https://www.kaggle.com/datasets/shayanfazeli/heartbeat) and [PTB Diagnostic ECG Database](https://www.kaggle.com/datasets/shayanfazeli/heartbeat) (both hosted together on Kaggle as `mitbih_train.csv`, `mitbih_test.csv`, `ptbdb_normal.csv`, `ptbdb_abnormal.csv`).

Open `ECG_Heartbeat_Classification.ipynb` and run top to bottom.

## 🧠 Skills Demonstrated

`Python` · `TensorFlow / Keras` · `1D CNN architecture design` · `LSTM` · `Random Forest (scikit-learn)` · `SMOTE / imbalanced-learn` · `hyperparameter tuning` · `model evaluation (confusion matrix, ROC-AUC, F1)` · `benchmarking ML vs DL models` · `time-series signal classification`

---

*Author: Mohammed Fadil — MSc Data Science, Northumbria University Newcastle*
