"""Evaluate a trained model on a split with Dice and IoU (per image, per class).

Ultralytics reports mAP; this script adds the segmentation metrics that are easier to interpret:
Dice and IoU between the ground-truth tumor region and the union of predicted tumor regions.

Usage:
    python src/evaluate.py --weights weights/best.pt --data data/busi_yolo/data.yaml
    python src/evaluate.py --weights weights/best.pt --data data/busi_yolo/data.yaml --split val --conf 0.3
"""
import argparse
import glob
import os

import cv2
import numpy as np
import pandas as pd
import yaml
from ultralytics import YOLO

from visualize_predictions import dice_iou, load_gt_mask, plot_examples, predicted_mask


def evaluate_split(model, data_yaml, split="test", conf=0.25):
    """Return a DataFrame with one row per image: class, Dice, IoU, tumor size, detected flag."""
    with open(data_yaml) as f:
        cfg = yaml.safe_load(f)
    img_rel = cfg[split]                                   # e.g. 'images/test'
    img_dir = os.path.join(cfg["path"], img_rel)
    lbl_dir = os.path.join(cfg["path"], img_rel.replace("images", "labels", 1))

    rows = []
    for img_path in sorted(glob.glob(os.path.join(img_dir, "*.png"))):
        stem = os.path.splitext(os.path.basename(img_path))[0]
        lbl_path = os.path.join(lbl_dir, stem + ".txt")
        shape = cv2.imread(img_path).shape[:2]
        gt = load_gt_mask(lbl_path, shape)                                         # ground truth (0/1)
        pr = predicted_mask(model.predict(img_path, conf=conf, verbose=False)[0], shape)  # prediction (0/1)
        dice, iou = dice_iou(gt, pr)
        rows.append(dict(image=img_path, label=lbl_path, cls=stem.split("_")[0],
                         dice=dice, iou=iou, detected=bool(pr.sum() > 0),
                         tumor_fraction=float(gt.sum()) / (shape[0] * shape[1])))
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--weights", required=True)
    p.add_argument("--data", required=True, help="data.yaml from prepare_dataset.py")
    p.add_argument("--split", default="test", choices=["train", "val", "test"])
    p.add_argument("--conf", type=float, default=0.25, help="Confidence threshold for predictions")
    p.add_argument("--output", default="results", help="Folder for the CSV and figures")
    p.add_argument("--n-examples", type=int, default=4, help="How many best/worst examples to plot")
    args = p.parse_args()

    model = YOLO(args.weights)
    df = evaluate_split(model, args.data, args.split, args.conf)

    os.makedirs(os.path.join(args.output, "figures"), exist_ok=True)
    csv_path = os.path.join(args.output, f"evaluation_{args.split}.csv")
    df.to_csv(csv_path, index=False)

    print(f"\n=== {args.split} split, conf={args.conf}, {len(df)} images ===")
    print(f"Mean Dice: {df.dice.mean():.3f}   Mean IoU: {df.iou.mean():.3f}")
    print("\nBy class:")
    print(df.groupby("cls")[["dice", "iou"]].mean().round(3).to_string())
    print(f"\nImages with NO predicted tumor (missed): {(~df.detected).sum()} of {len(df)}")

    # Save best and worst examples for the README / error analysis
    ranked = df.sort_values("dice", ascending=False)
    n = min(args.n_examples, len(df))
    plot_examples(model, ranked.head(n), args.conf, "Best predictions",
                  os.path.join(args.output, "figures", f"best_{args.split}.png"), show=False)
    plot_examples(model, ranked.tail(n).iloc[::-1], args.conf, "Worst predictions",
                  os.path.join(args.output, "figures", f"worst_{args.split}.png"), show=False)
    print(f"\nSaved: {csv_path} and figures in {os.path.join(args.output, 'figures')}")


if __name__ == "__main__":
    main()
