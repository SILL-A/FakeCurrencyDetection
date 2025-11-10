# 💵 Fake Currency Detection Using CNN and XGBoost

An ensemble deep learning and machine learning–based system for detecting counterfeit Indian currency notes.  
Developed as part of a research project at **Vellore Institute of Technology (VIT), Vellore**.

---

## 📘 Abstract

Counterfeit currency poses a serious threat to economic stability and public trust.  
This project introduces an **ensemble approach** combining **DenseNet121 (CNN)** for deep visual feature extraction with multiple **machine learning classifiers** — Logistic Regression, SVM, Random Forest, and XGBoost — for robust and high-accuracy fake currency detection.

The final ensemble achieved an accuracy of **98.62%**, outperforming individual models.

---

## 🧠 Methodology Overview

1. **Dataset Preparation**
   - 3,858 images of Indian currency (1929 real + 1929 fake)
   - Split: 70% Training | 15% Validation | 15% Testing
   - Preprocessing using `ImageDataGenerator` (normalization & augmentation)

2. **Model Architecture**
   - Base model: **DenseNet121** (transfer learning from ImageNet)
   - Fine-tuned last 20 layers for Indian currency images
   - Added Global Average Pooling & Dropout (0.3)
   - Optimizer: `Adam (lr=1e-4)`
   - Loss: Binary Crossentropy

3. **Machine Learning Models**
   - Logistic Regression  
   - Support Vector Machine (RBF Kernel)  
   - Random Forest  
   - XGBoost  

4. **Ensemble Learning**
   - Combined CNN + ML models using **Soft Voting**
   - Also implemented pairwise ensembles (DenseNet121 + each ML model)
   - Achieved **98.62% accuracy**

---

## 📊 Results Summary

| Model | Accuracy (%) |
|:---------------------------------|:-------------:|
| DenseNet121 | 95.86 |
| Logistic Regression | 96.90 |
| SVM (RBF) | 97.59 |
| Random Forest | 97.24 |
| XGBoost | 97.24 |
| **DenseNet121 + XGBoost** | **97.59** |
| **DenseNet121 + All Models (Ensemble)** | **98.62** |

---

## ⚙️ Setup Instructions

### 1️⃣ Clone the Repository
```bash
git clone https://github.com/yourusername/FakeCurrencyDetection.git
cd FakeCurrencyDetection
```
### 2️⃣ Install Dependencies
```bash
pip install -r requirements.txt
```
### 3️⃣ Prepare Dataset

Create the following folder structure:
dataset/
├── REAL/
│   ├── note1.jpg
│   ├── note2.jpg
│   └── ...
└── FAKE/
    ├── note1.jpg
    ├── note2.jpg
    └── ...

🧾 Full dataset (1929 real + 1929 fake) can be downloaded from:
👉 Google Drive Link – [Fake Currency Dataset](https://drive.google.com/drive/folders/15W0C4aQM1-4DQirJlfHas1DvwCdVBfF_?usp=sharing)

### Running the Project

Open FINAL_SET.ipynb in Google Colab or Jupyter Notebook and run all cells sequentially.
It performs the following:

Mounts dataset from Drive

Preprocesses images

Trains CNN models (ResNet50, EfficientNetB4, DenseNet121)

Extracts deep embeddings

Trains ML models (Logistic Regression, SVM, Random Forest, XGBoost)

Combines them via ensemble learning

Evaluates models using confusion matrices, ROC curves, and accuracy plots



