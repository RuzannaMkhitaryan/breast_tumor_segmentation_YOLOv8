"""Helper functions to compare ground truth with model predictions.

Used by evaluate.py and by the notebooks (add src/ to sys.path, then import).
"""
import os

import cv2
import matplotlib
import matplotlib.pyplot as plt
import numpy as np


def load_gt_mask(label_path, shape):
    """Rebuild the ground-truth binary mask (0/1) from a YOLO polygon label file."""
    h, w = shape
    mask = np.zeros((h, w), dtype=np.uint8)
    if not os.path.exists(label_path):
        return mask
    with open(label_path) as f:
        for line in f.read().splitlines():
            parts = line.split()
            if len(parts) < 7:  # need class id + at least 3 points
                continue
            coords = np.array(parts[1:], dtype=float).reshape(-1, 2)   # (N, 2) normalized x, y
            pts = np.round(coords * [w, h]).astype(np.int32)            # back to pixel coordinates
            cv2.fillPoly(mask, [pts], 1)                                # fill the polygon with 1s
    return mask


def predicted_mask(result, shape):
    """Union of all predicted tumor instances as one binary mask at the ORIGINAL image size."""
    pm = np.zeros(shape, dtype=np.uint8)
    if result.masks is not None:
        for poly in result.masks.xy:  # polygons already in original-image pixel coordinates
            if len(poly) >= 3:
                cv2.fillPoly(pm, [poly.astype(np.int32)], 1)
    return pm


def dice_iou(gt, pr):
    """Dice coefficient and IoU between two binary masks (1.0 = perfect overlap)."""
    gt, pr = gt.astype(bool), pr.astype(bool)
    if gt.sum() == 0 and pr.sum() == 0:  # nothing to find and nothing predicted
        return 1.0, 1.0
    inter = np.logical_and(gt, pr).sum()
    union = np.logical_or(gt, pr).sum()
    dice = 2.0 * inter / (gt.sum() + pr.sum())
    iou = inter / union
    return float(dice), float(iou)


def plot_examples(model, rows, conf=0.25, title="", save_path=None, show=True):
    """Draw [image | ground truth | prediction] for each row of `rows`.

    `rows` is a DataFrame with columns: image (path), label (path), dice.
    """
    n = len(rows)
    fig, axes = plt.subplots(n, 3, figsize=(10, 3.2 * n), squeeze=False)
    for k, (_, r) in enumerate(rows.iterrows()):
        img = cv2.cvtColor(cv2.imread(r["image"]), cv2.COLOR_BGR2RGB)
        shape = img.shape[:2]
        gt = load_gt_mask(r["label"], shape)
        pr = predicted_mask(model.predict(r["image"], conf=conf, verbose=False)[0], shape)
        axes[k, 0].imshow(img)
        axes[k, 0].set_title("Image")
        axes[k, 1].imshow(img)
        axes[k, 1].imshow(np.ma.masked_equal(gt, 0), alpha=0.5, cmap="Greens")  # hide zeros so only tumor is tinted
        axes[k, 1].set_title("Ground truth")
        axes[k, 2].imshow(img)
        axes[k, 2].imshow(np.ma.masked_equal(pr, 0), alpha=0.5, cmap="Reds")
        axes[k, 2].set_title(f"Prediction (Dice {r['dice']:.2f})")
        for a in axes[k]:
            a.axis("off")
    fig.suptitle(title)
    fig.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        fig.savefig(save_path, dpi=130)
    if show:
        plt.show()
    plt.close(fig)
