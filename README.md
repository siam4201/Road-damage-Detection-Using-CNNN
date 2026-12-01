# Road Surface Crack Detection (CNN / U-Net)

Supervised deep learning semantic segmentation for road pavement crack detection using **U-Net** and a hybrid **BCE + Dice Loss** with PyTorch and Albumentations.

---

## Features

- **End-to-End Architecture**: Custom U-Net semantic segmentation network (~7.85M parameters).
- **Hybrid Loss Function**: Balanced combination of Binary Cross-Entropy (BCE) and Soft Dice Loss for handling imbalanced crack pixels.
- **Robust Augmentation Pipeline**: Geometric (flips, 90-degree rotations) and photometric (brightness, contrast, Gaussian noise) augmentations via Albumentations.
- **Training Optimizations**: Automatic Mixed Precision (AMP), `ReduceLROnPlateau` learning rate scheduling, and early stopping.
- **Multi-Mode Evaluation**: Quantitative evaluation across confidence thresholds (IoU, Dice, Precision, Recall, Pixel Accuracy) and single-image inference overlay generation.

---

---

## Demo

<img width="800" height="450" alt="demo-ezgif com-cut" src="https://github.com/user-attachments/assets/4dd9cd2d-28e5-48cc-8e50-342d368f690f" />

https://youtu.be/cp4fkJ68-w0 

---

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Dataset Structure

Dataset manifests are pre-configured in `data/crack/splits/`. Place images and binary mask annotations in their corresponding directories:

```
data/
└── crack/
    ├── closeup/           # Close-up crack images and masks
    │   ├── images/
    │   └── masks/
    ├── dashcam/           # Dashcam / drone view images and masks
    │   ├── images/
    │   └── masks/
    └── splits/            # Train, validation, and test CSV manifests
        ├── train.csv
        ├── val.csv
        └── test.csv
```

### 3. Training

Run the training pipeline:

```bash
python train.py
```

- Hyperparameters (e.g., `IMG_HEIGHT`, `IMG_WIDTH`, `BATCH_SIZE`, `EPOCHS`, `LR`) can be configured directly at the top of `train.py`.
- Checkpoints and training logs will be saved to `experiments/crack_stage2_unet_finetuned/`.

### 4. Evaluation & Inference

#### Full Test Set Quantitative Evaluation
Evaluate test set performance across various classification thresholds ($0.20$ to $0.50$):

```bash
python evaluate.py
```

#### Single Image Prediction
Run crack segmentation on a single image and export an overlay visualization:

```bash
python evaluate.py --image path/to/image.jpg --output output_overlay.jpg
```

Optional arguments:
- `--checkpoint`: Path to a custom `.pth` weights file (defaults to `experiments/crack_stage2_unet_finetuned/best_model.pth`).

---

## Repository Structure

```
Road-damage-detection-using-cnn/
├── .gitignore                     # Git ignore rules for datasets, checkpoints, and caches
├── README.md                      # Project documentation
├── requirements.txt               # Dependencies list
├── train.py                       # Self-contained U-Net training pipeline
├── evaluate.py                    # Quantitative evaluation and inference script
├── data/
│   ├── README.md                  # Dataset source links and notes
│   └── crack/
│       ├── closeup/               # Close-up image/mask dataset
│       ├── dashcam/               # Dashcam image/mask dataset
│       └── splits/                # Pre-generated split manifests (CSV)
└── experiments/
    └── crack_stage2_unet_finetuned/
        ├── best_model.pth         # Saved best model weights
        ├── config_snapshot.json   # Snapshot of training configuration
        └── train_log.csv          # Per-epoch training & validation metrics log
```
