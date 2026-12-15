"""Fine-tune a pretrained YOLOv8-seg model on the prepared BUSI dataset.

Usage:
    python src/train.py --data data/busi_yolo/data.yaml
    python src/train.py --data data/busi_yolo/data.yaml --model yolov8s-seg.pt --epochs 150 --name busi_s
"""
import argparse
import json
import os
import shutil

from ultralytics import YOLO


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True, help="Path to data.yaml created by prepare_dataset.py")
    p.add_argument("--model", default="yolov8n-seg.pt", help="Pretrained weights: yolov8{n,s,m,l,x}-seg.pt")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--patience", type=int, default=20, help="Early stopping: epochs without improvement")
    p.add_argument("--name", default="busi_yolov8n_seg", help="Run name (folder inside runs/)")
    p.add_argument("--device", default=None, help="e.g. 0 for GPU, cpu for CPU (default: auto)")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    model = YOLO(args.model)  # downloads COCO-pretrained weights the first time (transfer learning)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        patience=args.patience,
        seed=args.seed,
        device=args.device,
        flipud=0.0,  # ultrasound has a fixed top/bottom, so vertical flips would be unrealistic
        fliplr=0.5,  # horizontal flips are anatomically fine
        project=os.path.abspath("runs"),
        name=args.name,
        exist_ok=True,
    )

    # Ask the trainer where it stored the best checkpoint (robust across Ultralytics versions)
    best_path = str(model.trainer.best)
    print("Best weights:", best_path)

    # Copy to a stable location so predict.py / README can always use weights/best.pt
    os.makedirs("weights", exist_ok=True)
    shutil.copy(best_path, os.path.join("weights", "best.pt"))

    # Final evaluation on the TEST split, which was never used for training or model selection
    best = YOLO(best_path)
    m = best.val(data=args.data, split="test", device=args.device)
    metrics = {
        "split": "test",
        "mask_precision": float(m.seg.mp),
        "mask_recall": float(m.seg.mr),
        "mask_mAP50": float(m.seg.map50),
        "mask_mAP50_95": float(m.seg.map),
        "box_mAP50": float(m.box.map50),
        "model": args.model,
        "epochs_requested": args.epochs,
    }
    os.makedirs("results", exist_ok=True)
    with open("results/test_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
