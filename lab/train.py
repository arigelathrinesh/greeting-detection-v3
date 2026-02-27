# LAB: Transfer learning script to train the model to detect staff uniforms.
import argparse
import os

from ultralytics import YOLO


def parse_args():
    parser = argparse.ArgumentParser(description="Train YOLOv8 on staff dataset")
    parser.add_argument("--model", type=str, default="yolov8s.pt",
                        help="Base model to fine-tune (default: yolov8s.pt)")
    parser.add_argument("--data", type=str, default=None,
                        help="Path to data.yaml (auto-detected if not set)")
    parser.add_argument("--epochs", type=int, default=100,
                        help="Number of training epochs")
    parser.add_argument("--imgsz", type=int, default=640,
                        help="Image size for training")
    parser.add_argument("--batch", type=int, default=16,
                        help="Batch size")
    parser.add_argument("--patience", type=int, default=15,
                        help="Early stopping patience (epochs without improvement)")
    parser.add_argument("--device", type=str, default=None,
                        help="Device: 'cpu', '0' (cuda), 'mps' (Apple Silicon). Auto-detected if not set.")
    parser.add_argument("--resume", action="store_true",
                        help="Resume training from last checkpoint")
    return parser.parse_args()


def main():
    args = parse_args()

    # Auto-detect data.yaml path
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_yaml = args.data or os.path.join(project_root, "yolo-staff-dataset", "data.yaml")

    if not os.path.exists(data_yaml):
        print(f"[ERROR] data.yaml not found at: {data_yaml}")
        return

    print("=" * 60)
    print("  YOLO Staff Detection — Training")
    print("=" * 60)
    print(f"  Base model  : {args.model}")
    print(f"  Dataset     : {data_yaml}")
    print(f"  Epochs      : {args.epochs}")
    print(f"  Image size  : {args.imgsz}")
    print(f"  Batch size  : {args.batch}")
    print(f"  Patience    : {args.patience}")
    print(f"  Device      : {args.device or 'auto'}")
    print("=" * 60)

    # Load base model (downloads automatically if not cached)
    model = YOLO(args.model)

    # Build training kwargs
    train_kwargs = {
        "data": data_yaml,
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "patience": args.patience,
        "verbose": True,
        "plots": True,                # Generate confusion matrix, PR curves, etc.
        "save": True,                 # Save checkpoints
        "project": os.path.join(project_root, "runs", "detect"),
        "name": "train",
    }

    if args.device:
        train_kwargs["device"] = args.device

    if args.resume:
        train_kwargs["resume"] = True

    # Start training
    results = model.train(**train_kwargs)

    # Print summary
    print("\n" + "=" * 60)
    print("  Training Complete!")
    print("=" * 60)

    weights_dir = os.path.join(project_root, "runs", "detect", "train", "weights")
    best_pt = os.path.join(weights_dir, "best.pt")

    if os.path.exists(best_pt):
        size_mb = os.path.getsize(best_pt) / (1024 * 1024)
        print(f"  Best weights : {best_pt} ({size_mb:.1f} MB)")
        print(f"\n  To copy to production:")
        print(f"    cp {best_pt} {os.path.join(project_root, 'models', 'staff_det_yolov8s_v1.pt')}")
    else:
        print("  [WARN] best.pt not found — check training logs for errors.")

    print("=" * 60)


if __name__ == "__main__":
    main()
