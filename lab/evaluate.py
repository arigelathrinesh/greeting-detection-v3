# EVALUATION PIPELINE: Assessing YOLOv8s Performance on Test Data
# Validates the trained weights against the unseen test split.
# Generates Confusion Matrices, Precision-Recall curves, and mAP metrics.
import argparse
import os

from ultralytics import YOLO


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate trained YOLO model")
    parser.add_argument("--model", type=str, default=None,
                        help="Path to trained model (auto-detected from runs/ if not set)")
    parser.add_argument("--data", type=str, default=None,
                        help="Path to data.yaml")
    parser.add_argument("--imgsz", type=int, default=640,
                        help="Image size for evaluation")
    parser.add_argument("--split", type=str, default="test",
                        choices=["train", "val", "test"],
                        help="Which split to evaluate on")
    parser.add_argument("--device", type=str, default=None,
                        help="Device: 'cpu', '0' (cuda), 'mps'")
    return parser.parse_args()


def main():
    args = parse_args()

    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    # Auto-detect model path
    model_path = args.model
    if not model_path:
        # Check production models/ first, then training runs/
        prod_model = os.path.join(project_root, "models", "staff_det_yolov8s_v1.pt")
        train_model = os.path.join(project_root, "runs", "detect", "train", "weights", "staff_det_yolov8s_v1.pt")

        if os.path.exists(prod_model):
            model_path = prod_model
        elif os.path.exists(train_model):
            model_path = train_model
        else:
            print("[ERROR] No trained model found. Run train.py first.")
            print(f"  Checked: {prod_model}")
            print(f"  Checked: {train_model}")
            return

    # Auto-detect data.yaml
    data_yaml = args.data or os.path.join(project_root, "yolo-staff-dataset", "data.yaml")

    if not os.path.exists(data_yaml):
        print(f"[ERROR] data.yaml not found: {data_yaml}")
        return

    print("=" * 60)
    print("  YOLO Staff Detection — Evaluation")
    print("=" * 60)
    print(f"  Model       : {model_path}")
    print(f"  Dataset     : {data_yaml}")
    print(f"  Split       : {args.split}")
    print(f"  Image size  : {args.imgsz}")
    print("=" * 60)

    # Load trained model
    model = YOLO(model_path)

    # Build eval kwargs
    val_kwargs = {
        "data": data_yaml,
        "imgsz": args.imgsz,
        "split": args.split,
        "verbose": True,
        "plots": True,
        "project": os.path.join(project_root, "runs", "detect"),
        "name": "eval",
    }

    if args.device:
        val_kwargs["device"] = args.device

    # Run evaluation
    metrics = model.val(**val_kwargs)

    # Print results
    print("\n" + "=" * 60)
    print("  Evaluation Results")
    print("=" * 60)
    print(f"  mAP50       : {metrics.box.map50:.4f}")
    print(f"  mAP50-95    : {metrics.box.map:.4f}")
    print(f"  Precision   : {metrics.box.mp:.4f}")
    print(f"  Recall      : {metrics.box.mr:.4f}")
    print("=" * 60)

    # Per-class breakdown
    class_names = model.names
    print("\n  Per-Class mAP50:")
    for i, ap50 in enumerate(metrics.box.ap50):
        name = class_names.get(i, f"class_{i}")
        print(f"    {name:15s} : {ap50:.4f}")

    # Pass/fail check
    target_map50 = 0.85
    if metrics.box.map50 >= target_map50:
        print(f"\n  ✅ PASS — mAP50 ({metrics.box.map50:.4f}) >= {target_map50}")
    else:
        print(f"\n  ⚠️  BELOW TARGET — mAP50 ({metrics.box.map50:.4f}) < {target_map50}")
        print("  Consider: more training epochs, data augmentation, or dataset review.")

    print("=" * 60)


if __name__ == "__main__":
    main()
