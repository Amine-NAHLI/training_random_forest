<div align="center">

# 🧠 Training Random Forest — Vulnerability Prediction Model

### _Machine Learning Pipeline for Network Vulnerability Classification_

<p>
  <img src="https://img.shields.io/badge/Python-3.8%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python"/>
  <img src="https://img.shields.io/badge/scikit--learn-RandomForest-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white" alt="scikit-learn"/>
  <img src="https://img.shields.io/badge/Model_Size-~5.1_GB-FF6F00?style=for-the-badge" alt="Model Size"/>
  <img src="https://img.shields.io/badge/Dataset-2.3M_CVEs-critical?style=for-the-badge" alt="Dataset"/>
  <img src="https://img.shields.io/badge/Pipeline-Phase_2_🧠-purple?style=for-the-badge" alt="Phase 2"/>
</p>

<br/>

**This repository contains the complete training pipeline for the AI vulnerability prediction model used by [Smart Network Mapper](https://github.com/Amine-NAHLI/smart-network-mapper). It trains a Random Forest classifier on CVE-based network service data to predict whether a detected service/port combination is vulnerable.**

</div>

---

## 🔗 Project Ecosystem

This repository is **Phase 2** of the [Smart Network Mapper](https://github.com/Amine-NAHLI/smart-network-mapper) pipeline:

```
 ┌──────────────────────┐     ┌──────────────────────────┐     ┌──────────────────────────┐     ┌─────────────────────┐
 │  📊 CVE Dataset      │     │  🧠 Training Random      │     │  🛰️ Smart Network        │     │  📚 SNM Docs        │
 │     Generator        │ ──▶ │     Forest               │ ──▶ │     Mapper               │ ◀── │     (Website)       │
 │                      │     │  ★ YOU ARE HERE ★         │     │                          │     │                     │
 │  NVD API → CSV       │     │  Normalize → Train → PKL │     │  Scan + ML + Reports     │     │  Docs + Download    │
 └──────────────────────┘     └──────────────────────────┘     └──────────────────────────┘     └─────────────────────┘
        Phase 1                       Phase 2                         Phase 3                        Phase 4
```

| # | Repository | Role | Link |
|---|---|---|---|
| 1️⃣ | **CVE Dataset Generator** | Produces `dataset_model.csv` (input for this repo) | [![Repo](https://img.shields.io/badge/GitHub-cve--dataset--generator-blue?logo=github)](https://github.com/Amine-NAHLI/cve-dataset-generator) |
| 2️⃣ | **Training Random Forest** _(this repo)_ | Normalizes data, trains model, exports `.pkl` artifacts | [![Repo](https://img.shields.io/badge/GitHub-training__random__forest-blue?logo=github)](https://github.com/Amine-NAHLI/training_random_forest) |
| 3️⃣ | **Smart Network Mapper** | Consumes `.pkl` artifacts for real-time vulnerability prediction | [![Repo](https://img.shields.io/badge/GitHub-smart--network--mapper-blue?logo=github)](https://github.com/Amine-NAHLI/smart-network-mapper) |
| 4️⃣ | **SNM Docs** | Interactive documentation website & download portal | [![Repo](https://img.shields.io/badge/GitHub-snm--docs-blue?logo=github)](https://github.com/Amine-NAHLI/snm-docs) |

---

## 📊 Training Pipeline Overview

```mermaid
graph LR
    A["📄 dataset_model.csv<br/>(from cve-dataset-generator)"] -->|normalize_data.py| B["📄 dataset_model_normalized.csv<br/>Scaled Features"]
    B -->|code_training.py| C["🧠 vulnerability_model.pkl<br/>Trained RF Classifier"]
    B -->|code_training.py| D[📦 quantile_transformer.pkl]
    A -->|normalize_data.py| E[📦 scaler.pkl]
    B -->|code_training.py| F[📦 feature_names.pkl]
    C -->|Deploy| G["smart-network-mapper/model/"]
    D -->|Deploy| G
    E -->|Deploy| G
    F -->|Deploy| G
```

### Pipeline Steps

| Step | Script | Input | Output | Description |
|------|--------|-------|--------|-------------|
| **1. Normalize** | `normalize_data.py` | `dataset_model.csv` | `dataset_model_normalized.csv` + `scaler.pkl` | Fix scientific notation, apply **RobustScaler** to version and port columns |
| **2. Train** | `code_training.py` | `dataset_model_normalized.csv` | `vulnerability_model.pkl` + `quantile_transformer.pkl` + `feature_names.pkl` | Apply **QuantileTransformer**, train **Random Forest (500 trees)**, evaluate and save |

---

## 📁 Project Structure

```
training_random_forest/
│
├── 📄 normalize_data.py               # Step 1: Data preprocessing & normalization
├── 📄 code_training.py                # Step 2: Model training & evaluation
│
├── 📊 dataset_model.csv               # Raw CVE dataset (~440 MB)
│                                       #   └── Source: cve-dataset-generator
├── 📊 dataset_model_normalized.csv    # Normalized dataset (~566 MB)
│
├── 🧠 vulnerability_model.pkl         # Trained Random Forest model (~5.1 GB)
│                                       #   └── Deployed to: smart-network-mapper/model/
├── 📦 scaler.pkl                      # RobustScaler artifact (895 B)
├── 📦 quantile_transformer.pkl        # QuantileTransformer artifact (24 KB)
├── 📦 feature_names.pkl               # Feature column names (1.5 KB)
│
└── 📄 README.md                       # This file
```

---

## 🔬 Technical Details

### Dataset Origin

The input dataset `dataset_model.csv` is generated by [`cve-dataset-generator`](https://github.com/Amine-NAHLI/cve-dataset-generator) (Phase 1), which:
- Queries the **NVD/NIST API** for CVE vulnerability records
- Extracts service names, version numbers, ports, and protocols from CPE identifiers
- Generates balanced samples (vulnerable + patched versions)
- Applies **One-Hot Encoding** on categorical features (service, protocol, OS)

### Dataset Features

The model is trained on the following features extracted from CVE and network service data:

| Feature | Type | Description |
|---------|------|-------------|
| `port` | int | Network port number (0–65535) |
| `version_ma` | float | Major version number of the detected service |
| `version_mi` | float | Minor version number |
| `version_p` | float | Patch version number |
| `version_full` | float | Full version as a single numeric value |
| `service_*` | binary | One-hot encoded service name (apache, nginx, openssh, etc.) |
| `protocol_*` | binary | One-hot encoded protocol (tcp, udp) |
| `os_*` | binary | One-hot encoded operating system |
| **`vulnerable`** | **binary** | **Target variable** — 0 (safe) or 1 (vulnerable) |

> 📝 Total features: **91 columns** after encoding.

### Preprocessing Pipeline

```
Raw Data → Fix Scientific Notation → RobustScaler → QuantileTransformer → Ready for Training
```

1. **Scientific notation fix**: Columns `version_mi` and `version_full` may contain comma-separated or scientific notation values — these are cleaned and converted to proper floats.
2. **RobustScaler**: Applied to `[version_ma, version_mi, version_p, version_full, port]` — robust to outliers in version numbers.
3. **QuantileTransformer**: Applied to `[version_p, version_full]` — reduces the outsized influence of extreme patch/full version numbers.

### Model Hyperparameters

```python
RandomForestClassifier(
    n_estimators    = 500,       # Number of decision trees
    max_depth       = 25,        # Maximum tree depth
    min_samples_split = 4,       # Minimum samples to split a node
    min_samples_leaf  = 2,       # Minimum samples per leaf
    max_features    = 'sqrt',    # Features per split
    class_weight    = 'balanced', # Handle class imbalance
    bootstrap       = True,
    random_state    = 42,
    n_jobs          = -1         # Use all CPU cores
)
```

### Evaluation Metrics

The model is evaluated on a **20% stratified test split** with the following metrics:

| Metric | Description |
|--------|-------------|
| **Accuracy** | Overall correct predictions |
| **Precision** | True positive rate per class |
| **Recall** | Sensitivity per class |
| **F1-Score** | Harmonic mean of precision/recall |
| **Confusion Matrix** | True/False positive/negative breakdown |
| **Feature Importance** | Top 10 most influential features ranked |

---

## 🚀 How to Reproduce

### Prerequisites

```bash
pip install pandas scikit-learn numpy joblib
```

### Step 0: Generate the Dataset (Phase 1)

If you don't have `dataset_model.csv`, generate it first using [`cve-dataset-generator`](https://github.com/Amine-NAHLI/cve-dataset-generator):

```bash
git clone https://github.com/Amine-NAHLI/cve-dataset-generator.git
cd cve-dataset-generator
pip install -r requirements.txt
python build_dataset.py
copy dataset_model.csv ..\training_random_forest\
cd ..\training_random_forest
```

### Step 1: Normalize the Data

```bash
python normalize_data.py
```

**Output:**
- `dataset_model_normalized.csv` — cleaned & scaled dataset
- `scaler.pkl` — fitted RobustScaler (needed for inference)

### Step 2: Train the Model

```bash
python code_training.py
```

**Output:**
- `vulnerability_model.pkl` — trained Random Forest classifier (~5.1 GB)
- `quantile_transformer.pkl` — fitted QuantileTransformer
- `feature_names.pkl` — list of feature column names
- Console output with accuracy, classification report, confusion matrix, and feature importance

### Step 3: Deploy to Smart Network Mapper (Phase 3)

Copy the generated artifacts to the `model/` directory of the main application:

```bash
copy vulnerability_model.pkl   ..\smart-network-mapper\model\
copy scaler.pkl                ..\smart-network-mapper\model\
copy quantile_transformer.pkl  ..\smart-network-mapper\model\
copy feature_names.pkl         ..\smart-network-mapper\model\
```

---

## 🔗 Integration with Smart Network Mapper

The trained model is used by [`model/predictor.py`](https://github.com/Amine-NAHLI/smart-network-mapper/blob/main/model/predictor.py) in the main application:

```
┌─────────────────┐     ┌──────────────┐     ┌───────────────┐     ┌──────────────┐     ┌──────────────┐
│  Port Scanner   │ ──▶ │  RobustScaler│ ──▶ │   Quantile    │ ──▶ │ Random Forest│ ──▶ │ Wisdom Layer │
│  (banner grab)  │     │  (scaler.pkl)│     │  Transformer  │     │  Classifier  │     │  (heuristic) │
└─────────────────┘     └──────────────┘     └───────────────┘     └──────────────┘     └──────────────┘
  port, service,          normalize            reduce outlier         predict:           override edge
  version string          features              influence            🔴 Vulnerable         cases
                                                                     🟢 Safe
```

The prediction is then **complemented** by real-time NVD/NIST OSINT enrichment for a hybrid ML + deterministic defense-in-depth approach.

---

## 📦 Model Hosting

The trained model is hosted on **Hugging Face** for distribution:

- **Repository**: [aminenahli/smart-network-mapper-models](https://huggingface.co/aminenahli/smart-network-mapper-models)
- **Auto-download**: The [main application](https://github.com/Amine-NAHLI/smart-network-mapper) automatically downloads models on first launch if they are not present locally.

---

<div align="center">

**Made with ❤️ by [Amine Nahli](https://github.com/Amine-NAHLI)**

### 🔗 Related Repositories

[![CVE Dataset Generator](https://img.shields.io/badge/📊_CVE_Dataset_Generator-Phase_1-orange?style=for-the-badge)](https://github.com/Amine-NAHLI/cve-dataset-generator)
[![Smart Network Mapper](https://img.shields.io/badge/🛰️_Smart_Network_Mapper-Phase_3-green?style=for-the-badge)](https://github.com/Amine-NAHLI/smart-network-mapper)
[![SNM Docs](https://img.shields.io/badge/📚_SNM_Docs-Website-blue?style=for-the-badge)](https://github.com/Amine-NAHLI/snm-docs)

_July 2026 — Smart Network Mapper AI Training Pipeline_

</div>
