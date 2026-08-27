# Pediatric Pneumonia Classification using Self-Supervised Contrastive Learning (SimCLR)

This repository contains the complete source code for my undergraduate thesis (Skripsi) in Informatics. The project addresses the critical challenges of **label scarcity** and **imbalanced data** in medical imaging, specifically for pediatric pneumonia diagnosis.

By leveraging the **Self-Supervised Learning (SimCLR)** framework and a ResNet-18 backbone, this project delivers a robust, transparent, and clinically calibrated "second opinion" diagnostic model.

## 👨‍💻 Researcher Information
* **Name:** Kirouch Alqornie Gymnastiar
* **Degree:** Bachelor of Computer Science (Informatics)
* **University:** Universitas Muhammadiyah Malang, Indonesia
* **Advisor:** Yuda Munarko, S.Kom., M.Sc

---

## 🏗️ Data Architecture: Cross-Domain Strategy
This research adopts a cross-domain transfer learning scenario utilizing two independent Kaggle datasets:

1. **Source Domain (Pre-training): [RSNA Pneumonia Detection Challenge](https://www.kaggle.com/c/rsna-pneumonia-detection-challenge/)**
   * **Characteristics:** ~26,684 adult chest X-ray images.
   * **Role:** Utilized during the Self-Supervised Learning (SimCLR) phase. The model learns intrinsic lung feature extraction autonomously using contrastive augmentation, without requiring radiological annotations.

2. **Target Domain (Fine-Tuning): [Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)**
   * **Characteristics:** 5,856 pediatric chest X-ray images (ages 1-5) with extreme class imbalance (27% Normal vs. 73% Pneumonia).
   * **Role:** Utilized during the *Supervised Fine-Tuning* phase to adapt the model specifically for the pediatric demographic and validate feature transferability.

---

## ✨ Key Methodology Highlights
This project implements several architectural and computational innovations to solve classic medical image processing challenges, ensuring the model is highly accurate, safe, and clinically accountable:

* **Anatomy-Preserving Transform:** Modified the augmentation pipeline (replacing conventional `RandomResizedCrop` with lightweight `Affine` transforms) to prevent the cropping of vital organs (heart and rib borders) during Positive Pair generation in the SimCLR phase.
* **Imbalance Mitigation:** Integrated `WeightedRandomSampler` in the Dataloader, combined with Dropout (50%) and Weight Decay (1e-2), to prevent the model from overfitting to the majority class.
* **Optimal Decision Threshold (Youden's J Statistic):** Mathematically calibrated the probability threshold based on the ROC curve. This minimizes False Positives (false alarms in healthy children) without sacrificing infection sensitivity.
* **Explainable AI (Grad-CAM++):** Conducted visual audits to prove that the model accurately locks its attention on pathological infiltrates (fluid patches) rather than innate anatomical or machine artifacts.
* **Latent Space Analysis (t-SNE):** Generated 2D mappings to validate the proposed architecture's effectiveness in separating healthy and infected X-ray clusters compared to conventional baselines.

---

## ⚙️ Compute Infrastructure & Execution Instructions
Due to the massive dataset size (>1 GB) and GitHub's storage limits, the raw data and final model weights (`.pth`) are not included. However, the I/O pipeline is highly optimized for cloud execution.

### Step 1: Local Preprocessing (VSCode / Terminal)
To prevent Out-Of-Memory (OOM) errors on Google Colab, initial pixel representation processing for the RSNA Dataset is done locally.
1. Download the RSNA dataset from Kaggle to your local machine.
2. Run `00_preprocessing_rsna_lokal.py`. This script extracts raw DICOM files to `.jpg`, standardizes the resolution to 224x224, and compresses them into `rsna_preprocessed.zip`.
3. Upload `rsna_preprocessed.zip` and the original Pediatric Chest X-Ray archive to your Google Drive.

### Step 2: Google Colab Execution (Start from Cell 1)
Open the main notebook (`Pneumonia.ipynb`) in Google Colab. The code features an accelerated I/O architecture:
* **Authentication:** The notebook will request permission to mount your Google Drive.
* **I/O Acceleration (Crucial):** To avoid network latency bottlenecks, the system does *not* read images directly from Google Drive. Instead, it dynamically copies and extracts the `.zip` files into Colab's local NVMe SSD storage, significantly reducing training cycle times.
* **Hardware Initialization:** Execute Cell 1 to configure GPU/CUDA parameters.

### Step 3: End-to-End Training & Evaluation
After successfully running Cell 1, execute the remaining cells sequentially. The pipeline will automatically process:
1. Exploratory Data Analysis (EDA) / Visual Inspection.
2. Self-Supervised Pre-training (SimCLR).
3. Knowledge Transfer (Fine-Tuning).
4. Confusion Matrix Generation and Threshold Calibration.
5. Grad-CAM++ and t-SNE Visualization Rendering.
