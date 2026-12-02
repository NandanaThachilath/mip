# Enhanced YOLO Framework for Malaria Parasite Detection

## Overview

This project presents an enhanced YOLO-based framework for malaria parasite detection using microscopic blood smear images. The proposed architecture integrates Pyramid Vision Transformer V2-B2 (PVTv2-B2), Texture-Aware Convolution Layers (TCL), and Adaptive Spatial Feature Fusion (ASFF) to improve feature extraction and multi-scale object detection.

The implementation is provided in a Kaggle-compatible Jupyter Notebook, which includes automatic dataset detection, label preprocessing, anchor optimization, model construction, training, validation, and testing.

## Proposed Architecture

The proposed framework consists of the following components:

### 1. PVTv2-B2 Backbone

A Pyramid Vision Transformer V2-B2 backbone is implemented to extract hierarchical features at multiple scales. Pretrained ImageNet-1K weights are loaded using the `timm` library when available.

### 2. Texture-Aware Convolution Layer (TCL)

Texture-aware convolution layers are incorporated into the feature extraction pipeline to capture important textural and morphological characteristics of malaria parasites.

### 3. Adaptive Spatial Feature Fusion (ASFF)

ASFF combines feature maps from different scales (P3, P4, and P5) using adaptive spatial weights, enabling effective multi-scale feature representation.

### 4. Lateral Convolution

Lateral convolution layers project and align feature channels between the backbone, fusion modules, and detection head.

### 5. YOLO Detection Head

The enhanced feature representations are passed to the YOLO detection head for parasite localization and classification.

## Dataset

The framework supports six classes:

| Class ID | Class        |
| -------- | ------------ |
| 0        | Uninfected   |
| 1        | Rings        |
| 2        | Trophozoites |
| 3        | Schizonts    |
| 4        | Gametocytes  |
| 5        | Leukocytes   |

The dataset follows the YOLO annotation format, with separate training, validation, and testing directories.

Expected dataset structure:

```text
yolo_dataset/
│
├── train/
│   ├── images/
│   └── labels/
│
├── train_augmented/
│   ├── images/
│   └── labels/
│
├── val/
│   ├── images/
│   └── labels/
│
└── test/
    ├── images/
    └── labels/
```

## Implementation Workflow

The notebook follows these major stages:

1. **Environment Setup:** Installs dependencies, configures Kaggle working directories, and detects GPU availability.
2. **Dataset Detection:** Automatically searches Kaggle input directories and extracts ZIP datasets when necessary.
3. **Label Correction:** Corrects augmented dataset annotations.
4. **Label Validation:** Checks annotation validity before training.
5. **Anchor Optimization:** Uses K-means clustering to generate nine anchors based on bounding-box dimensions.
6. **Model Construction:** Builds the enhanced YOLO architecture with PVTv2-B2, TCL, lateral convolution, and ASFF.
7. **Model Training:** Trains the detection model using the prepared dataset.
8. **Validation:** Evaluates the trained model on the validation set.
9. **Testing:** Evaluates the model using the test dataset.

## Training Configuration

| Parameter               | Configuration    |
| ----------------------- | ---------------- |
| Backbone                | PVTv2-B2         |
| Pretrained backbone     | ImageNet-1K      |
| Detection framework     | Ultralytics YOLO |
| Number of classes       | 6                |
| Number of anchors       | 9                |
| Input image size        | 640 × 640        |
| Batch size              | 16               |
| Epochs                  | 60               |
| Optimizer               | Adam             |
| Initial learning rate   | 0.0001           |
| Learning rate scheduler | Cosine           |
| Early stopping patience | 20               |
| Mosaic augmentation     | 1.0              |
| MixUp augmentation      | 0.1              |
| Copy-Paste augmentation | 0.1              |

The notebook also includes automatic batch-size and image-size reduction when GPU out-of-memory errors occur.

## Repository Structure

```text
Malaria-Parasite-Detection/
│
├── notebook37b7ed173b.ipynb
│
├── mip.py
├── pre2.py
├── arg2.py
│
└── README.md
```

**Main implementation:** `notebook37b7ed173b.ipynb`

The Jupyter Notebook contains the complete enhanced model architecture and training pipeline.

## Requirements

The notebook installs the following dependencies:

- PyTorch
- Scikit-learn
- Ultralytics
- timm
- NumPy
- OpenCV
- PyYAML
- Matplotlib

## Execution

### Step 1: Open the Notebook

Open `notebook37b7ed173b.ipynb` using Kaggle Notebooks.

### Step 2: Add the Dataset

Attach the malaria parasite dataset to the Kaggle notebook.

The notebook automatically searches for the dataset and extracts ZIP files when required.

### Step 3: Run the Notebook

Execute all notebook cells.

The pipeline automatically performs:

- Dataset detection and preparation.
- Augmented-label correction and validation.
- K-means anchor generation.
- Enhanced YOLO model construction.
- Model training for 60 epochs.
- Validation and testing.

### Step 4: Access Results

Training outputs are saved under:

```text
/kaggle/working/runs/yolov3_pvtv2b2_tcl_asff/train/
```

## Evaluation Metrics

The model uses object detection evaluation metrics available through the Ultralytics validation pipeline, including:

- Precision
- Recall
- Mean Average Precision at IoU 0.5 (mAP\@0.5)
- Mean Average Precision across IoU thresholds 0.5–0.95 (mAP\@0.5:0.95)

## Key Contributions

- Integration of PVTv2-B2 for hierarchical feature extraction.
- Texture-Aware Convolution for capturing parasite morphological features.
- Adaptive Spatial Feature Fusion for multi-scale feature integration.
- K-means-based anchor optimization.
- Automated dataset preparation and annotation validation.
- An integrated training, validation, and testing pipeline.

