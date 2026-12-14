# Breast Tumor Segmentation with YOLOv8

## Overview

This project explores the application of deep learning and computer vision for breast tumor segmentation in ultrasound images using **YOLOv8-seg**.

The goal is to develop an instance segmentation model that identifies and outlines tumor regions in breast ultrasound images. The project uses the Breast Ultrasound Images Dataset (BUSI), which contains ultrasound images from normal, benign, and malignant cases, together with segmentation masks.

## Objectives

- Explore and analyze a medical imaging dataset.
- Perform image preprocessing and prepare segmentation annotations.
- Convert ground-truth masks into YOLO segmentation format.
- Train a YOLOv8 segmentation model using transfer learning.
- Evaluate model performance using segmentation metrics.
- Visualize and analyze model predictions.

## Dataset

**Breast Ultrasound Images Dataset (BUSI)**

Source: [Kaggle – Breast Ultrasound Images Dataset](https://www.kaggle.com/datasets/aryashah2k/breast-ultrasound-images-dataset)

The dataset contains three categories:

- Normal
- Benign
- Malignant

For this project, benign and malignant images with available tumor masks will be used for segmentation.

The segmentation task will use a single class: `tumor`.

*Note: The model is designed for tumor localization and segmentation, not for diagnosing cancer or distinguishing benign from malignant tumors.*

## Methodology

1. **Exploratory Data Analysis (EDA):** Examine image distributions, dimensions, class balance, and segmentation masks.
2. **Data Preprocessing:** Prepare images and corresponding masks for model training.
3. **Annotation Conversion:** Convert segmentation masks into YOLO polygon annotation format.
4. **Model Training:** Fine-tune a pretrained YOLOv8 segmentation model.
5. **Evaluation:** Analyze model performance using precision, recall, mAP and segmentation metrics.
6. **Visualization:** Compare original images, ground-truth masks, and predicted tumor regions.

## Model

- YOLOv8-seg
- Transfer learning with pretrained weights
- Single-class tumor segmentation

## Project Structure

```text
breast-tumor-segmentation-yolov8/
│
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_data_preparation.ipynb
│   └── 03_yolov8_training_evaluation.ipynb
│
├── src/
│   ├── prepare_dataset.py
│   └── visualize_predictions.py
│
├── results/
│   ├── figures/
│   └── predictions/
│
├── README.md
├── requirements.txt
├── .gitignore
└── LICENSE
```

## Technologies

- Python
- PyTorch
- Ultralytics YOLOv8
- OpenCV
- NumPy
- Pandas
- Matplotlib
- Jupyter Notebook

## Results

*To be updated after model training and evaluation.*

This section will include:
- Training and validation performance.
- Segmentation evaluation metrics.
- Prediction visualizations.
- Error analysis and observations.

## Limitations

This project is an educational computer vision experiment using a publicly available dataset. Its results are not intended for clinical use or medical diagnosis.

## Future Improvements

- Experiment with different YOLOv8 model sizes.
- Compare segmentation performance across benign and malignant cases.
- Investigate data augmentation strategies.
- Explore other medical image segmentation architectures.

## Author

**Ruzanna Mkhitaryan**

[GitHub](https://github.com/RuzannaMkhitaryan)

---

*This project was developed as a practical exploration of deep learning and computer vision in medical imaging.*
