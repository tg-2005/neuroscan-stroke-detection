# NeuroScan: Multimodal AI for Early Stroke Detection & Lesion Localization

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-3776AB.svg?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch 2.2+](https://img.shields.io/badge/pytorch-2.2+-EE4C2C.svg?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Flask Backend](https://img.shields.io/badge/backend-Flask-000000.svg?logo=flask&logoColor=white)](https://flask.palletsprojects.com/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Status: Production Ready](https://img.shields.io/badge/status-active-success.svg)]()

**NeuroScan** is an advanced, dual-modality clinical decision support system designed for rapid, automated stroke detection and lesion localization from non-contrast Head CT and Brain MRI neuroimages.

---

## 📑 Table of Contents
- [System Architecture](#-system-architecture)
- [Key Features](#-key-features)
- [Benchmark Results](#-benchmark-results)
- [Visual Evaluation Gallery](#-visual-evaluation-gallery)
- [Repository Structure](#-repository-structure)
- [Installation & Setup](#-installation--setup)
- [Quickstart Guide](#-quickstart-guide)
- [Testing with Sample Data](#-testing-with-sample-data)
- [API Reference](#-api-reference)
- [Medical Disclaimer](#-medical-disclaimer)

---

## 🧠 System Architecture

```
                       NeuroScan Diagnostic Engine
                                    │
          ┌─────────────────────────┴─────────────────────────┐
          │                                                   │
  [Non-Contrast CT]                                      [Brain MRI]
          │                                                   │
   Ensemble Voting                                    Hybrid CNN-ViT
  ┌───────┼───────┐                                   ┌───────┼───────┐
GoogLeNet InceptionV3 Hybrid CNN-ViT              ResNet50+CBAM   Swin-T
  (30%)     (35%)       (35%)                     (Local Focus) (Global)
          │                                                   │
    Weighted Soft Vote                              CAFM Cross-Attention
          └─────────────────────────┬─────────────────────────┘
                                    │
                           Grad-CAM Heatmaps
                                    │
                    Web UI & Branded Clinical PDF Report
```

### 1. Non-Contrast Head CT: 3-Model Ensemble
- **Architecture**: Soft-voting ensemble combining:
  - **GoogLeNet** (30% weight) - multi-receptive field feature extraction.
  - **InceptionV3** (35% weight) - asymmetric factorized spatial convolutions.
  - **Hybrid CNN-ViT** (35% weight) - ResNet50 with CBAM attention integrated with Swin Transformer.
- **Optimization**: Class-weighted Focal Loss ($\gamma = 2.0$) and Weighted Random Sampler addressing class imbalance.

### 2. Brain MRI: Hybrid Dual-Branch Network
- **Local Feature Branch**: ResNet-50 backbone with **CBAM** (Convolutional Block Attention Module) at Stages 3 & 4.
- **Global Context Branch**: Hierarchical **Swin Transformer** (Swin-T) for cross-hemispheric semantic context.
- **Fusion**: **CAFM** (Cross-Attention Feature Fusion Module) aligning token spaces before classification.

---

## 📊 Benchmark Results

### Model Performance Metrics

| Modality | Model / Pipeline | Accuracy | Macro ROC-AUC | Ischemic Recall | Hemorrhagic Recall |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **CT** | Baseline (2-Model) | 87.1% | 91.4% | 82.9% | 85.4% |
| **CT** | **3-Model Ensemble (Ours)** | **91.8%** | **96.7%** | **90.0%** | **94.5%** |
| **MRI** | Baseline (ResNet-50) | 92.4% | 94.8% | 91.2% | 89.6% |
| **MRI** | **Hybrid CBAM + Swin-T (Ours)** | **97.3%** | **99.9%** | **97.8%** | **95.7%** |

---

## 🖼️ Visual Evaluation Gallery

### 1. CT Scan Performance Analysis
| Baseline vs. Ensemble Comparison | Confusion Matrix |
| :---: | :---: |
| ![CT Comparison](report_figures/fig_ct_baseline_vs_ensemble_comparison.png) | ![CT Confusion Matrix](report_figures/fig_ct_confusion_matrix.png) |

### 2. MRI Model Performance Analysis
| Baseline vs. Hybrid Comparison | Confusion Matrix |
| :---: | :---: |
| ![MRI Comparison](report_figures/fig_mri_baseline_vs_hybrid_comparison.png) | ![MRI Confusion Matrix](report_figures/fig_mri_confusion_matrix.png) |

---

## 📁 Repository Structure

```
neuroscan-stroke-detection/
├── sample_data/                     # Sample CT & MRI scans for instant testing
│   ├── ct/                          # Sample hemorrhagic, ischemic, and normal CT scans
│   └── mri/                         # Sample hemorrhagic, ischemic, and normal MRI scans
├── report_figures/                  # High-resolution benchmark comparison charts
├── sproject/neuroscan/              # Clinical dashboard web application
│   ├── app.py                       # Flask inference service & API endpoints
│   ├── index.html                   # Interactive UI with Grad-CAM viewer & PDF export
│   └── static/                      # Generated visualization artifacts
├── preprocessed/stroke_detection/   # CT deep learning pipeline (ensemble, models, engine)
├── mri/stroke_mri/                  # MRI deep learning pipeline (CBAM, Swin-T, CAFM fusion)
├── generate_report_figures.py       # Benchmark chart generation script
├── requirements.txt                 # Unified project dependencies
├── run_neuroscan.bat                # Windows one-click launcher
└── README.md                        # Documentation
```

---

## ⚙️ Installation & Setup

### Prerequisites
- Python 3.11 or higher
- Git
- NVIDIA GPU with CUDA support (optional, CPU inference supported)

### Setup Steps
```bash
# 1. Clone the repository
git clone https://github.com/tg-2005/neuroscan-stroke-detection.git
cd neuroscan-stroke-detection

# 2. Create and activate a virtual environment
python -m venv venv
# On Windows:
venv\Scripts\activate
# On Linux/macOS:
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt
```

---

## 🚀 Quickstart Guide

### Option 1: One-Click Windows Launcher
Double-click `run_neuroscan.bat` in the root folder. It verifies the environment, checks model checkpoints, and launches `http://localhost:5000` in your default browser.

### Option 2: Manual Start
```bash
cd sproject/neuroscan
python app.py
```
Open **`http://localhost:5000`** in your browser.

---

## 🧪 Testing with Sample Data

Test scans are provided in `sample_data/` for immediate verification:

| Modality | Diagnostic Condition | Test Image Path |
| :--- | :--- | :--- |
| **CT** | **Hemorrhagic Stroke** | `sample_data/ct/hemorrhagic_sample.png` |
| **CT** | **Ischemic Stroke** | `sample_data/ct/ischemic_sample.png` |
| **CT** | **Normal (Non-Stroke)** | `sample_data/ct/normal_sample.png` |
| **MRI** | **Hemorrhagic Stroke** | `sample_data/mri/hemorrhagic_sample.png` |
| **MRI** | **Ischemic Stroke** | `sample_data/mri/ischemic_sample.png` |
| **MRI** | **Normal (Non-Stroke)** | `sample_data/mri/normal_sample.png` |

---

## 📡 API Reference

| Endpoint | Method | Description |
| :--- | :--- | :--- |
| `/` | `GET` | Clinical dashboard user interface |
| `/api/models` | `GET` | Active model architectures, weights, and status |
| `/api/stats` | `GET` | Cumulative analyzed scan count |
| `/api/analyze` | `POST` | Multipart upload (`file`, `modality`, `patient_name`, `patient_id`) returning predictions, probabilities, and Grad-CAM maps |

---

## ⚖️ Medical Disclaimer

*NeuroScan is developed for academic, scientific, and research purposes. It serves as a clinical decision support tool and is not intended to replace professional judgment or formal radiological diagnosis by a licensed medical practitioner.*
