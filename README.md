<div align="center">

# 🛡️ Hybrid CNN Network Traffic Classification

### Deep Learning-Based Intrusion Detection & Network Traffic Analysis

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue?style=flat-square&logo=python)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange?style=flat-square&logo=tensorflow)](https://www.tensorflow.org/)
[![Keras](https://img.shields.io/badge/Keras-2.x-red?style=flat-square&logo=keras)](https://keras.io/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-latest-yellowgreen?style=flat-square&logo=scikit-learn)](https://scikit-learn.org/)
[![License](https://img.shields.io/badge/License-Educational-lightgrey?style=flat-square)](LICENSE)

*An end-to-end deep learning pipeline for classifying network traffic and detecting intrusions using 1D Convolutional Neural Networks.*

</div>

---

## 📋 Table of Contents

- [Overview](#-overview)
- [Architecture](#-architecture)
- [Project Structure](#-project-structure)
- [Dataset](#-dataset)
- [Pipeline](#-pipeline)
- [Model Training](#-model-training)
- [Results & Evaluation](#-results--evaluation)
- [Installation](#-installation)
- [Usage](#-usage)
- [Output](#-output)
- [Future Improvements](#-future-improvements)
- [Author](#-author)

---

## 🔍 Overview

This project implements a **Hybrid 1D Convolutional Neural Network (CNN)** for network traffic classification and intrusion detection. It processes raw network flow features through a structured preprocessing pipeline and classifies traffic into multiple categories — enabling robust identification of both benign and malicious network behavior.

The system is designed to be modular, scalable, and production-ready, supporting tasks such as anomaly detection, multi-class traffic labeling, and cybersecurity threat analysis.

---

## 🏗️ Architecture

```
Input Features
      │
      ▼
┌─────────────────────┐
│   Preprocessing     │  ← Missing value handling, MinMaxScaler, reshaping
└─────────────────────┘
      │
      ▼
┌─────────────────────┐
│  Conv1D Layer       │  ← Local pattern extraction
│  BatchNorm + ReLU   │
│  MaxPooling1D       │
└─────────────────────┘
      │
      ▼
┌─────────────────────┐
│  Conv1D Layer       │  ← Deeper feature learning
│  BatchNorm + ReLU   │
│  MaxPooling1D       │
│  Dropout            │
└─────────────────────┘
      │
      ▼
┌─────────────────────┐
│  Dense Layers       │  ← Classification head
│  Dropout            │
│  Softmax Output     │
└─────────────────────┘
      │
      ▼
  Traffic Label
```

---

## 📁 Project Structure

```
Hybrid-CNN-Network-Traffic-Classification/
│
├── data/
│   └── subset_balanced.parquet      # Balanced network traffic dataset
│
├── src/
│   └── main.py                      # Main training and evaluation script
│
├── hybrid_cnn_model.h5              # Saved trained model (generated)
├── requirements.txt                 # Python dependencies
├── README.md
└── .gitignore
```

---

## 📊 Dataset

The dataset (`subset_balanced.parquet`) contains network flow features representative of real-world traffic patterns, including both normal and attack traffic. It is stored in [Apache Parquet](https://parquet.apache.org/) format for efficient I/O.

| Property         | Detail                      |
|------------------|-----------------------------|
| Format           | `.parquet`                  |
| Target Column    | `MappedClassLabel`          |
| Sampling         | Balanced across classes     |
| Feature Types    | Numeric (flow-level stats)  |

> **Note:** The dataset should be placed at `data/subset_balanced.parquet` before running the pipeline.

---

## ⚙️ Pipeline

### 1. Data Preprocessing

| Step                      | Description                                         |
|---------------------------|-----------------------------------------------------|
| Missing Value Handling    | Drops or imputes NaN/infinite values                |
| Duplicate Check           | Removes duplicate records                           |
| Non-Numeric Removal       | Strips non-numeric columns (except target)          |
| Feature Scaling           | Normalizes features to `[0, 1]` via MinMaxScaler    |
| Reshaping                 | Reshapes input to `(samples, features, 1)` for CNN  |
| Shuffling                 | Randomizes sample order before splitting            |
| Train/Test Split          | Stratified split to preserve class distribution     |

### 2. Model Architecture

| Layer               | Configuration                          |
|---------------------|----------------------------------------|
| Conv1D (×2)         | Increasing filters, `kernel_size=3`    |
| BatchNormalization  | After each Conv1D block                |
| MaxPooling1D        | `pool_size=2`                          |
| Dropout             | Rate: 0.3–0.5                          |
| Dense               | Fully connected classification head   |
| Output              | Softmax — multi-class probabilities    |

---

## 🚀 Model Training

| Parameter         | Value                          |
|-------------------|--------------------------------|
| Optimizer         | Adam                           |
| Loss Function     | Sparse Categorical Crossentropy|
| Epochs            | 15 (with early stopping)       |
| Batch Size        | 128                            |
| Early Stopping    | Monitors `val_loss`, patience=3|
| LR Reduction      | ReduceLROnPlateau              |

---

## 📈 Results & Evaluation

The model is evaluated on a held-out test set using the following metrics:

- ✅ **Test Accuracy** & **Test Loss**
- 📋 **Classification Report** — Precision, Recall, F1-Score per class
- 🔲 **Confusion Matrix** — Visual heatmap of predictions vs. ground truth

---

## 🛠️ Installation

**1. Clone the repository:**

```bash
git clone https://github.com/your-username/Hybrid-CNN-Network-Traffic-Classification.git
cd Hybrid-CNN-Network-Traffic-Classification
```

**2. (Recommended) Create a virtual environment:**

```bash
python -m venv venv
source venv/bin/activate        # macOS/Linux
venv\Scripts\activate           # Windows
```

**3. Install dependencies:**

```bash
pip install -r requirements.txt
```

---

## ▶️ Usage

```bash
python src/main.py
```

The script will automatically:
1. Load and preprocess the dataset
2. Build and compile the CNN model
3. Train with early stopping and LR scheduling
4. Evaluate on the test set
5. Display the confusion matrix
6. Save the trained model

---

## 📦 Output

| Output                    | Description                              |
|---------------------------|------------------------------------------|
| `hybrid_cnn_model.h5`     | Saved Keras model for future inference   |
| Console logs              | Training loss/accuracy per epoch         |
| Classification Report     | Per-class Precision, Recall, F1          |
| Confusion Matrix Plot     | Heatmap visualization                    |

