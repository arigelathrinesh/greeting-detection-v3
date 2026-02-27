"""
Dataset Validation Script
=========================
Draws YOLO bounding boxes on random samples from the dataset
so you can visually verify that labels are correct.

Usage:
    python lab/validate_dataset.py --samples 10
    python lab/validate_dataset.py --samples 5 --split validation
"""

import argparse
import os
import random

import cv2
import yaml


# Colors per class (BGR) — visually distinct
CLASS_COLORS = {
    0: (0, 200, 255),   # bpcl-staff  → orange-yellow
    1: (255, 150, 0),   # hpcl-staff  → blue
    2: (0, 140, 255),   # iocl-staff  → red-orange
}


def load_class_names(data_yaml_path):
    """Read class names from data.yaml."""
    with open(data_yaml_path, "r") as f:
        data = yaml.safe_load(f)
    return data["names"]


def parse_yolo_label(label_path):
    """Parse a YOLO label file into list of (class_id, cx, cy, w, h)."""
    annotations = []
    if not os.path.exists(label_path):
        return annotations

    with open(label_path, "r") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            class_id = int(parts[0])
            cx, cy, w, h = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
            annotations.append((class_id, cx, cy, w, h))

    return annotations


def draw_annotations(image, annotations, class_names):
    """Draw bounding boxes and class labels on the image."""
    img_h, img_w = image.shape[:2]

    for class_id, cx, cy, w, h in annotations:
        # Convert normalized YOLO coords to pixel coords
        x1 = int((cx - w / 2) * img_w)
        y1 = int((cy - h / 2) * img_h)
        x2 = int((cx + w / 2) * img_w)
        y2 = int((cy + h / 2) * img_h)

        # Clamp to image boundaries
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(img_w, x2), min(img_h, y2)

        color = CLASS_COLORS.get(class_id, (200, 200, 200))
        label = class_names[class_id] if class_id < len(class_names) else f"class_{class_id}"

        # Draw box
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)

        # Draw label background + text
        label_text = f"{label} ({class_id})"
        (tw, th), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(image, (x1, y1 - th - 8), (x1 + tw + 4, y1), color, -1)
        cv2.putText(image, label_text, (x1 + 2, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)

    return image


def main():
    parser = argparse.ArgumentParser(description="Validate YOLO dataset labels visually")
    parser.add_argument("--samples", type=int, default=10,
                        help="Number of random samples to validate")
    parser.add_argument("--split", type=str, default="train",
                        choices=["train", "validation", "test"],
                        help="Which data split to sample from")
    parser.add_argument("--dataset", type=str, default="yolo-staff-dataset",
                        help="Path to dataset directory")
    args = parser.parse_args()

    # Paths
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    dataset_dir = os.path.join(project_root, args.dataset)
    images_dir = os.path.join(dataset_dir, "images", args.split)
    labels_dir = os.path.join(dataset_dir, "labels", args.split)
    data_yaml = os.path.join(dataset_dir, "data.yaml")
    output_dir = os.path.join(project_root, "output", "validation")

    # Validate paths
    if not os.path.isdir(images_dir):
        print(f"[ERROR] Images directory not found: {images_dir}")
        return
    if not os.path.exists(data_yaml):
        print(f"[ERROR] data.yaml not found: {data_yaml}")
        return

    # Load class names
    class_names = load_class_names(data_yaml)
    print(f"[INFO] Classes: {class_names}")
    print(f"[INFO] Sampling {args.samples} images from '{args.split}' split")

    # Get all image files
    image_extensions = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
    all_images = [
        f for f in os.listdir(images_dir)
        if os.path.splitext(f)[1].lower() in image_extensions
    ]

    if not all_images:
        print(f"[ERROR] No images found in {images_dir}")
        return

    # Random sample
    sample_count = min(args.samples, len(all_images))
    sampled = random.sample(all_images, sample_count)

    # Create output directory
    os.makedirs(output_dir, exist_ok=True)

    print(f"[INFO] Found {len(all_images)} images, sampling {sample_count}")
    print(f"[INFO] Saving annotated images to: {output_dir}\n")

    for i, img_name in enumerate(sampled, 1):
        img_path = os.path.join(images_dir, img_name)
        label_name = os.path.splitext(img_name)[0] + ".txt"
        label_path = os.path.join(labels_dir, label_name)

        # Read image
        image = cv2.imread(img_path)
        if image is None:
            print(f"  [{i}/{sample_count}] SKIP — could not read: {img_name}")
            continue

        # Parse labels
        annotations = parse_yolo_label(label_path)

        # Draw and save
        annotated = draw_annotations(image.copy(), annotations, class_names)
        out_path = os.path.join(output_dir, f"val_{i:02d}_{img_name}")
        cv2.imwrite(out_path, annotated)

        classes_found = [class_names[a[0]] for a in annotations if a[0] < len(class_names)]
        print(f"  [{i}/{sample_count}] {img_name} — {len(annotations)} boxes — {classes_found}")

    print(f"\n[DONE] Saved {sample_count} annotated images to {output_dir}")


if __name__ == "__main__":
    main()
