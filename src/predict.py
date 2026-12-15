"""Segment tumors in breast ultrasound images and save overlay images.

Usage:
    python src/predict.py --weights weights/best.pt --source examples/sample.png
    python src/predict.py --weights weights/best.pt --source path/to/folder --output results/predictions

NOT for clinical use: this is an educational computer-vision project.
"""
import argparse
import glob
import os

import cv2
from ultralytics import YOLO


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--weights", required=True, help="Trained weights (.pt)")
    p.add_argument("--source", required=True, help="An image file or a folder of images")
    p.add_argument("--output", default="results/predictions", help="Where to save the overlays")
    p.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    args = p.parse_args()

    if not os.path.exists(args.weights):
        raise SystemExit(f"Weights not found: {args.weights}. Train first (src/train.py) or download them "
                         f"(see README).")

    os.makedirs(args.output, exist_ok=True)
    model = YOLO(args.weights)

    # Accept either a single file or a whole folder
    if os.path.isfile(args.source):
        paths = [args.source]
    else:
        paths = sorted(p for ext in ("*.png", "*.jpg", "*.jpeg") for p in glob.glob(os.path.join(args.source, ext)))
    if not paths:
        raise SystemExit(f"No images found in {args.source}")

    for path in paths:
        result = model.predict(path, conf=args.conf, verbose=False)[0]
        overlay = result.plot(boxes=False)  # draws the predicted mask (and label) on the image
        out_path = os.path.join(args.output, os.path.basename(path))
        cv2.imwrite(out_path, overlay)
        n = 0 if result.masks is None else len(result.masks)
        print(f"{os.path.basename(path)}: {n} tumor region(s) found -> {out_path}")


if __name__ == "__main__":
    main()
