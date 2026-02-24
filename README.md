# 🩺 TeleDerm — AI-Powered Tele-Dermatology Analysis System

TeleDerm is a deep learning–based dermatology analysis framework designed for automated skin lesion **classification** and **segmentation** using dermoscopic image datasets such as HAM10000 and ISIC.

The project demonstrates a complete end-to-end tele-dermatology pipeline including dataset processing, model training, evaluation, visualization, and error analysis.

---

## 🚀 Project Overview

TeleDerm aims to support remote dermatology diagnosis by leveraging computer vision models capable of:

* Skin lesion classification across multiple disease categories
* Lesion boundary segmentation for localization and measurement
* Model interpretability through visualization and analysis tools
* Robust evaluation with detailed performance metrics

The repository is structured to ensure reproducibility, modular experimentation, and research-grade analysis.

---

## 📂 Repository Structure

```
TeleDerm_Project/
│
├── data/                 # Metadata only (images excluded due to size)
├── classification/       # Skin lesion classification module
├── segmentation/         # Lesion segmentation module
├── notebooks/            # Exploratory analysis & experiments
├── src/                  # Core training and evaluation scripts
├── models/               # Saved weights (ignored)
├── outputs/              # Experiment outputs (ignored)
└── README.md
```

---

## 🧠 Methodology

### 🔹 Classification

* Dataset: HAM10000
* Transfer learning using ResNet architecture
* Class imbalance handling
* Performance evaluation with confusion matrix and class-wise metrics

### 🔹 Segmentation

* Dataset: ISIC 2018 lesion segmentation dataset
* U-Net architecture for pixel-level prediction
* Dice-based loss formulation
* Detailed quantitative and qualitative evaluation

---

## ⚙️ Installation

Clone the repository:

```bash
git clone https://github.com/Abhishekreddy3236/TeleDerm_Analysis.git
cd TeleDerm_Analysis
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## ▶️ Usage

### Classification

```bash
python src/train.py
python src/evaluate.py
```

### Segmentation

```bash
python src/seg_train.py
python src/seg_evaluate.py
```

---

## 📊 Outputs

The pipeline generates:

* Training curves
* Confusion matrices
* Segmentation visualizations
* Metrics summaries
* Error analysis reports

Large artifacts are excluded from version control.

---

## 📦 Dataset

Datasets are not included due to size limitations.

Download from:

* HAM10000 dataset (skin lesion classification)
* ISIC 2018 dataset (lesion segmentation)

Place datasets inside the `data/` directory following expected structure.

---

## 🎯 Future Work

* Multi-modal tele-dermatology integration
* Mobile deployment pipeline
* Diffusion-based lesion synthesis
* Semi-supervised learning for low-label scenarios
* Clinical interpretability enhancements

---

## 👨‍💻 Author

**Abhishek Reddy**
AI & Deep Learning Research Enthusiast

---
