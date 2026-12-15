# Breast Tumor Segmentation with YOLOv8

## Overview

This project applies deep learning and computer vision to breast tumor segmentation in ultrasound images using **YOLOv8-seg**.

The goal is an instance segmentation model that identifies and outlines tumor regions in breast ultrasound images. It uses the Breast Ultrasound Images Dataset (BUSI), which contains ultrasound images of normal, benign and malignant cases together with segmentation masks.

> **Disclaimer:** This is an educational computer-vision project. It is not a medical device and must not be used for diagnosis.

## Objectives

- Explore and analyze a medical imaging dataset.
- Prepare segmentation annotations and convert masks to YOLO format.
- Train a YOLOv8 segmentation model with transfer learning.
- Evaluate with segmentation metrics (mAP, Dice, IoU).
- Visualize and analyze model predictions and failure cases.

## Dataset

**Breast Ultrasound Images Dataset (BUSI)**
Source: [Kaggle - Breast Ultrasound Images Dataset](https://www.kaggle.com/datasets/aryashah2k/breast-ultrasound-images-dataset)

| Class | Images | Used for segmentation |
|---|---|---|
| Benign | 437 | yes |
| Malignant | 210 | yes |
| Normal | 133 | no (no tumor to segment) |
| **Total** | **780** | **646** after removing 1 exact duplicate |

The segmentation task uses a single class: `tumor`. The model localizes and outlines tumors; it does **not** distinguish benign from malignant or diagnose cancer.

**Key findings from the exploratory analysis** ([notebook](notebooks/data_exploration.ipynb)):

- Images vary widely in size (639 distinct height/width combinations), so YOLOv8 letterboxing is used.
- 17 images have more than one mask file; these are merged into a single mask.
- One image appears twice with conflicting class labels (benign and malignant); only one copy is kept.
- Malignant tumors are much larger than benign ones (median 12.1% vs 3.8% of the image area).
- Only 9.4% of tumors cover less than 1% of the image.
- The tumor is darker than its surroundings in 75.4% of the images.

## Project Structure

```text
breast_tumor_segmentation_YOLOv8/
│
├── notebooks/
│   ├── data_exploration.ipynb           # EDA and findings
│   ├── data_preparation.ipynb           # runs the pipeline + sanity checks
│   └── YOLOv8_training_evaluation.ipynb # training, metrics, error analysis
│
├── src/
│   ├── prepare_dataset.py        # BUSI masks -> YOLO polygon labels + train/val/test split
│   ├── train.py                  # fine-tune YOLOv8-seg, evaluate on the test split
│   ├── evaluate.py               # Dice / IoU per image and per class
│   ├── predict.py                # run a trained model on your own images
│   └── visualize_predictions.py  # helper functions for plots and metrics
│
├── README.md
├── requirements.txt
└── .gitignore
```

Folders such as `data/`, `runs/`, `weights/` and `results/` are created when you run the scripts. Datasets and model weights are not stored in the repository.

## How to Run

```bash
git clone https://github.com/RuzannaMkhitaryan/breast_tumor_segmentation_YOLOv8.git
cd breast_tumor_segmentation_YOLOv8
pip install -r requirements.txt
```

**1. Prepare the data** (downloads BUSI from Kaggle if `--data-root` is omitted):

```bash
python src/prepare_dataset.py --output data/busi_yolo
# or with a local copy of the dataset:
python src/prepare_dataset.py --data-root path/to/Dataset_BUSI_with_GT --output data/busi_yolo
```

**2. Train** (a GPU is strongly recommended; about 20 minutes for 100 epochs on a free Colab T4):

```bash
python src/train.py --data data/busi_yolo/data.yaml --model yolov8n-seg.pt --epochs 100
```

This saves the best checkpoint to `weights/best.pt` and the test metrics to `results/test_metrics.json`.

**3. Evaluate** (Dice and IoU on the held-out test split):

```bash
python src/evaluate.py --weights weights/best.pt --data data/busi_yolo/data.yaml
```

**4. Predict on your own images:**

```bash
python src/predict.py --weights weights/best.pt --source path/to/images --output results/predictions
```

### Run in Google Colab

| Notebook | Open |
|---|---|
| Data exploration | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/RuzannaMkhitaryan/breast_tumor_segmentation_YOLOv8/blob/main/notebooks/data_exploration.ipynb) |
| Data preparation | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/RuzannaMkhitaryan/breast_tumor_segmentation_YOLOv8/blob/main/notebooks/data_preparation.ipynb) |
| Training and evaluation | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/RuzannaMkhitaryan/breast_tumor_segmentation_YOLOv8/blob/main/notebooks/YOLOv8_training_evaluation.ipynb) |

Select a GPU runtime (Runtime > Change runtime type > T4 GPU) before training.

## Methodology

1. **Exploratory data analysis:** class balance, image sizes, data quality (duplicates, multi-mask images), tumor size and location, brightness and contrast.
2. **Preprocessing:** remove exact duplicate images, merge multi-mask images, stratified 70/15/15 train/val/test split (452 / 97 / 97 images, same benign/malignant ratio in each split).
3. **Annotation conversion:** binary masks converted to normalized YOLO polygons.
4. **Training:** YOLOv8n-seg pretrained on COCO, fine-tuned for 100 epochs with early stopping (patience 20). Vertical flips are disabled because the top of an ultrasound image (the skin surface) is always the same side; horizontal flips are used.
5. **Evaluation:** mask precision, recall and mAP (Ultralytics) plus Dice and IoU computed per image on the test split.
6. **Error analysis:** performance by class and tumor size, best and worst predictions.

## Results

Evaluated on the held-out **test split (97 images)** with the best checkpoint (YOLOv8n-seg, 100 epochs, confidence threshold 0.25 for Dice/IoU).

| Metric | Value |
|---|---|
| Mask mAP@0.5 | 0.846 |
| Mask mAP@0.5:0.95 | 0.578 |
| Mask precision | 0.919 |
| Mask recall | 0.788 |
| Mean Dice | 0.782 (median 0.903) |
| Mean IoU | 0.704 |
| Tumors with no prediction | 4 of 97 |

| Class | Mean Dice | Mean IoU |
|---|---|---|
| Benign | 0.817 | 0.752 |
| Malignant | 0.709 | 0.602 |

### Figures

**Training curves** (validation metrics per epoch)

![Training curves](results/figures/training_curves.png)

**Dice distribution and Dice by tumor size** (test split)

![Dice distribution](results/figures/dice_distribution.png)
![Dice by tumor size](results/figures/dice_by_size.png)

**Best predictions** (green = ground truth, red = prediction)

![Best predictions](results/figures/best_test.png)

**Worst predictions**

![Worst predictions](results/figures/worst_test.png)

Full outputs are in the [training notebook](notebooks/YOLOv8_training_evaluation.ipynb).

### Observations

- **Most tumors are segmented well, a minority are not.** The median Dice (0.90) is much higher than the mean (0.78), so a smaller group of poor predictions pulls the average down.
- **The model is conservative.** Precision (0.92) is higher than recall (0.79): it more often misses a tumor or part of one than it predicts a tumor where there is none. Four test images received no prediction at all.
- **Benign tumors scored higher than malignant ones** (Dice 0.82 vs 0.71). Malignant tumors are larger on average, and a likely contributing factor is their more irregular shape, but this was not tested here.
- **Tumor size does not explain the failures on its own.** The rank correlation between tumor size and Dice is weak (Spearman -0.09). In the size analysis only 4 of 97 test images fall in the "small" bucket, so conclusions about small tumors are not reliable.
- **Training was stable after an early spike.** Validation loss jumps in the first few epochs, then flattens while training loss keeps falling, a sign of mild overfitting on a small dataset. Validation mAP was still creeping up at epoch 100, so the early-stopping patience was never triggered.
- **Validation scores were higher than test scores** (mask mAP@0.5 0.911 vs 0.846). The validation split was used to select the best checkpoint, so the test numbers are the more honest estimate.

## Limitations

- Small public dataset (646 segmentation images); the test set has only 97 images, so differences of a few points between runs are not meaningful. All results come from a single training run and a single split.
- BUSI has no patient identifiers, so images from the same patient may appear in both train and test, which can make scores optimistic.
- Images come from a single source; results may not transfer to other scanners or clinics.
- Dice and IoU treat all predicted tumors as one region and use ground truth rebuilt from the polygon labels, which differs slightly from the original masks.
- Not intended for clinical use or medical diagnosis.

## Future Improvements

- Compare larger YOLOv8 model sizes (`s`, `m`).
- Experiment with stronger data augmentation.
- Group-aware splits if patient information becomes available.
- Try other medical segmentation architectures (U-Net, SAM fine-tuning).

## Technologies

Python, PyTorch, Ultralytics YOLOv8, OpenCV, NumPy, Pandas, Matplotlib, scikit-learn, Jupyter / Google Colab

## Author

**Ruzanna Mkhitaryan** - [GitHub](https://github.com/RuzannaMkhitaryan)

---

*Developed as a practical exploration of deep learning and computer vision in medical imaging.*
