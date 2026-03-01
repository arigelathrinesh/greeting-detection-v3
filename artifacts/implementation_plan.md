# Greeting Detection V3 — Implementation Plan

Build a real-time petrol bunk staff greeting detection system from scratch, combining lessons learned from v1 (EfficientNet classifier) and v2 (color-based + Pose detection).

## Modifications to the Gemini Plan

| # | Gemini's Original Plan | What Changed in V3 | Why |
|---|------------------------|--------------------|----|
| 1 | **Two-stage detection**: YOLOv8s (person) → EfficientNet-B0 (staff brand) | **Single-stage detection**: Custom YOLO trained on **3 staff-only classes** (`bpcl-staff`, `hpcl-staff`, `iocl-staff`) | Dataset has 1,610 images labeled with only staff classes. The `person` class in [data.yaml](file:///Users/thrinesharigela/Algofusion/greeting-detection-v3/yolo-staff-dataset/data.yaml) was a Roboflow artifact with **zero actual labels** — completely ignored. Single model = faster + simpler. |
| 2 | Gemini mentions "Format Conversion: COCO → YOLO" | **Skipped** — dataset is already in YOLO format | Dataset already has `images/` and `labels/` in YOLO TXT format. No conversion needed. |
| 3 | Gemini uses MediaPipe **Hand Landmarker** | **MediaPipe Pose Landmarker** instead | Pose is far more robust for CCTV footage. See *MediaPipe Explanation* section below. |
| 4 | No mention of confidence weighting system | **Weighted multi-factor confidence scoring** | See *Weighted Confidence* section below. |
| 5 | Gemini proposes augmentation | **Removed** — augmentation already done before Roboflow upload | Re-augmenting would create unlabeled images since Roboflow annotations wouldn't carry over. |
| 6 | Gemini proposes `CSV or lightweight SQL` for logging | **JSON Lines (JSONL)** logging | Append-only, no DB overhead, easy analytics ingestion. |
| 7 | No YAML/CLI configuration | **YAML-based config** with CLI overrides | Dataclass defaults + YAML override + CLI flags. |

---

## MediaPipe: What's Different from Previous Versions

### v1 Used: MediaPipe **Hand Landmarker**
```
Person Crop → Hand Landmarker → Detects 2 hands → 21 landmarks per hand (fingertips, knuckles, wrist)
                                                    ↓
                                        Checks if fingertips of both hands are touching
```
**Problem**: In CCTV footage, hands are **blurred, tiny, and often occluded** by the body or other objects. The hand model frequently fails to detect any hands at all, giving 0 output.

### v3 Uses: MediaPipe **Pose Landmarker**
```
Person Crop → Pose Landmarker → Detects full body → 33 landmarks (head, shoulders, elbows, wrists, hips, etc.)
                                                      ↓
                                        Checks wrist positions relative to shoulders/nose
```
**Why this works better**:
- Pose detection works with the **entire upper body silhouette**, not just tiny hand regions
- Even if hands are blurry, the model can still estimate **wrist position** from the arm's overall shape
- Shoulder landmarks provide a **natural scale reference** (shoulder width) for normalizing distances
- Works reliably down to ~80px crop height, whereas hand detection needs much higher resolution

### Landmarks We Use (7 of 33)
| Index | Landmark | Role in Namaste Detection |
|-------|----------|---------------------------|
| 0  | Nose | Reference: hands must be below nose |
| 11 | Left Shoulder | Scale reference + chest-level check |
| 12 | Right Shoulder | Scale reference + chest-level check |
| 13 | Left Elbow | Arm folding check |
| 14 | Right Elbow | Arm folding check |
| 15 | Left Wrist | Primary gesture point |
| 16 | Right Wrist | Primary gesture point |

---

## Weighted Multi-Factor Confidence — How It Works

Instead of a binary "is/isn't Namaste" check, we compute a **confidence score from 0.0 to 1.0** using 5 weighted factors:

| Factor | Weight | What It Measures |
|--------|--------|------------------|
| **Closeness** | 50% | How close the wrists are together (normalized by shoulder width) |
| **Chest Level** | 20% | How close the hands are to chest/shoulder height |
| **Center Alignment** | 12% | How centered the hands are between the shoulders |
| **Elbow Alignment** | 8% | How close the elbows are (arms folded inward) |
| **Wrist Visibility** | 10% | How confident MediaPipe is about the wrist landmarks |

**Bonuses/Penalties**:
- +8% bonus if both arms are clearly folded
- +6% bonus if hands together + chest-level + below nose all pass
- −40% penalty if hands are above the nose (probably scratching head)

**Why this matters**: A simple threshold ("wrists within X pixels") would give lots of false positives (e.g., hands resting on hips, arms crossed casually). The weighted system ensures high confidence only when multiple body-language signals align simultaneously.

---

## How YOLO Training Works (Supervised Learning)

Your dataset is already in the exact format YOLO needs. Here's the step-by-step flow:

### Step 1: Your Labeled Data
Each image in `yolo-staff-dataset/` has a corresponding [.txt](file:///Users/thrinesharigela/Algofusion/greeting-v2/requirements.txt) label file:
```
# Example: 100_aug_1.txt
2 0.854280 0.550695 0.200560 0.629390
│    │         │         │         │
│    └─ center_x  center_y  width  height  (all normalized 0-1)
└── class index (1=bpcl, 2=hpcl, 3=iocl)
```
This is the **ground truth** — "here is a bpcl-staff at this location".

### Step 2: Transfer Learning (Not Training from Zero)
```
YOLOv8s.pt (pre-trained on COCO, knows 80 generic classes)
        ↓  Fine-tune
Your custom model (learns YOUR 3 staff classes)
```
We start with a model that already understands edges, shapes, textures, and object boundaries from training on millions of images. We then **fine-tune** it: freeze the early layers (feature extraction) and retrain the later layers (classification + localization) on YOUR staff images.

### Step 3: The Training Loop
```
For each epoch (1 to 100):
    For each batch of 16 images:
        1. Model predicts: "I think there's a bpcl-staff at (0.42, 0.51, 0.20, 0.63)"
        2. Compare to ground truth label: "Actually it's at (0.45, 0.55, 0.20, 0.63)"
        3. Calculate loss = how wrong was the prediction (location error + class error)
        4. Backpropagation: adjust model weights to reduce loss
    After each epoch:
        - Run on validation set, compute mAP50
        - If mAP50 improved → save as best.pt
        - If mAP50 hasn't improved for 15 epochs → stop early
```

### Step 4: What You Get
- `runs/detect/train/weights/best.pt` — your trained model
- `runs/detect/train/results.csv` — metrics per epoch
- `runs/detect/train/confusion_matrix.png` — which classes get confused

---

## Proposed Changes

### Project Structure: Lab vs Production

> [!IMPORTANT]
> Clear separation between **training lab** (one-time model preparation) and **production pipeline** (runs in real-time at the petrol bunk).

```
greeting-detection-v3/
│
├── ── ── ──  THE LAB (Training & Data Prep)  ── ── ──
│
├── lab/
│   ├── train.py                   # YOLO training script
│   ├── validate_dataset.py        # Draw bbox overlays to verify labels
│   └── evaluate.py                # Post-training evaluation script
│
├── yolo-staff-dataset/            # ← Already exists (1,610 images)
│   ├── data.yaml                  # 3 classes: bpcl-staff, hpcl-staff, iocl-staff
│   ├── images/
│   │   ├── train/
│   │   ├── validation/
│   │   └── test/
│   └── labels/
│       ├── train/
│       ├── validation/
│       └── test/
│
├── ── ── ──  PRODUCTION (Real-Time Pipeline)  ── ── ──
│
├── main.py                        # Pipeline entry point
├── config.yaml                    # Runtime configuration
├── models/                        # Trained weights (best.pt) go here
├── output/                        # Video output + event logs
│
├── src/
│   ├── __init__.py
│   ├── config.py                  # All dataclass configs
│   ├── video/
│   │   ├── __init__.py
│   │   └── video_processor.py     # Video ingestion (webcam/RTSP/file)
│   ├── detection/
│   │   ├── __init__.py
│   │   └── staff_detector.py      # Custom YOLO detection + ByteTrack
│   ├── gesture/
│   │   ├── __init__.py
│   │   └── pose_analyzer.py       # MediaPipe Pose Namaste detection
│   ├── greeting/
│   │   ├── __init__.py
│   │   └── greeting_tracker.py    # Temporal smoothing + debounce
│   └── utils/
│       ├── __init__.py
│       ├── logger.py              # JSONL event logger
│       └── visualizer.py          # Annotation overlay
│
├── ── ── ──  SHARED  ── ── ── ── ── ── ── ── ── ── ──
│
├── .gitignore
├── requirements.txt
└── tests/
    ├── __init__.py
    ├── test_config.py
    ├── test_staff_detector.py
    └── test_pose_analyzer.py
```

**The `lab/` folder is used ONCE** to train the model. After training, you copy `best.pt` into `models/` and never touch `lab/` again unless retraining. The `src/` folder is the **production code** that runs in real-time.

---

### Phase 1: Lab — Dataset & Training

#### [MODIFY] [data.yaml](file:///Users/thrinesharigela/Algofusion/greeting-detection-v3/yolo-staff-dataset/data.yaml)
- Fix to **3 classes** only (remove phantom `person` class)
- Remap class indices: `0=bpcl-staff`, `1=hpcl-staff`, `2=iocl-staff`
- Fix train/val/test split paths

#### [NEW] [validate_dataset.py](file:///Users/thrinesharigela/Algofusion/greeting-detection-v3/lab/validate_dataset.py)
- Draws bounding boxes on random samples to visually verify labels
- Saves annotated images to `output/validation/`

#### [NEW] [train.py](file:///Users/thrinesharigela/Algofusion/greeting-detection-v3/lab/train.py)
- Uses `ultralytics` YOLO API with transfer learning from `yolov8s.pt`
- Fine-tunes on your 3-class staff dataset
- Key params: `epochs=100`, `imgsz=640`, `batch=16`, `patience=15`

#### [NEW] [evaluate.py](file:///Users/thrinesharigela/Algofusion/greeting-detection-v3/lab/evaluate.py)
- Runs trained model on test split, prints mAP50, precision, recall

---

### Phase 2: Production Pipeline

#### [NEW] [config.py](file:///Users/thrinesharigela/Algofusion/greeting-detection-v3/src/config.py)
- All configuration as Python dataclasses
- [VideoConfig](file:///Users/thrinesharigela/Algofusion/greeting_detection_model/src/config.py#4-12) — source, resolution, FPS, reconnection
- [DetectionConfig](file:///Users/thrinesharigela/Algofusion/greeting_detection_model/src/config.py#14-19) — model path, confidence threshold, 3 staff classes
- [PoseConfig](file:///Users/thrinesharigela/Algofusion/greeting-v2/src/config.py#89-106) — MediaPipe Pose settings, landmark indices
- [NamasteThresholds](file:///Users/thrinesharigela/Algofusion/greeting-v2/src/config.py#108-118) + [NamasteConfidenceWeights](file:///Users/thrinesharigela/Algofusion/greeting-v2/src/config.py#120-131) — gesture detection params
- [GreetingTrackerConfig](file:///Users/thrinesharigela/Algofusion/greeting-v2/src/config.py#142-147) — smoothing window, confirmation ratio, cooldown
- [PipelineConfig](file:///Users/thrinesharigela/Algofusion/greeting-v2/src/config.py#154-168) — master config + YAML loader

#### [NEW] [video_processor.py](file:///Users/thrinesharigela/Algofusion/greeting-detection-v3/src/video/video_processor.py)
- OpenCV VideoCapture wrapper (webcam/file/RTSP)
- Auto-reconnect, frame resizing, FPS tracking

#### [NEW] [staff_detector.py](file:///Users/thrinesharigela/Algofusion/greeting-detection-v3/src/detection/staff_detector.py)
- Loads custom YOLO weights (`models/best.pt`)
- `model.track()` — detection + ByteTrack in one call
- **Only 3 staff classes** — no `person` class, no filtering needed
- Returns: `track_id`, `bbox`, [confidence](file:///Users/thrinesharigela/Algofusion/greeting-v2/src/gesture/namaste_detector.py#157-184), [brand](file:///Users/thrinesharigela/Algofusion/greeting_detection_model/src/detection/staff_classifier.py#101-117), `crop`
- Brand mapping: `bpcl-staff` → `BPCL`, `hpcl-staff` → `HPCL`, `iocl-staff` → `IOCL`

#### [NEW] [pose_analyzer.py](file:///Users/thrinesharigela/Algofusion/greeting-detection-v3/src/gesture/pose_analyzer.py)
- MediaPipe Pose Landmarker (auto-downloads model)
- Namaste detection using spatial geometry + weighted confidence scoring
- [detect(crop)](file:///Users/thrinesharigela/Algofusion/greeting-v2/src/gesture/namaste_detector.py#185-203) → [("Namaste", 0.87)](file:///Users/thrinesharigela/Algofusion/greeting_detection_model/main.py#143-205) or [("None", 0.0)](file:///Users/thrinesharigela/Algofusion/greeting_detection_model/main.py#143-205)
- [detect_batch(staff_detections)](file:///Users/thrinesharigela/Algofusion/greeting-v2/src/gesture/namaste_detector.py#204-219) → batch processing

#### [NEW] [greeting_tracker.py](file:///Users/thrinesharigela/Algofusion/greeting-detection-v3/src/greeting/greeting_tracker.py)
- Per-track sliding window + cooldown debounce
- Emits `GreetingEvent` on confirmation

#### [NEW] [logger.py](file:///Users/thrinesharigela/Algofusion/greeting-detection-v3/src/utils/logger.py) + [visualizer.py](file:///Users/thrinesharigela/Algofusion/greeting-detection-v3/src/utils/visualizer.py)
- JSONL event logging + bounding box / banner annotations

#### [NEW] [main.py](file:///Users/thrinesharigela/Algofusion/greeting-detection-v3/main.py)
- CLI args → init pipeline → main loop → graceful shutdown

---

## Verification Plan

### Lab Verification
1. **Dataset Validation**: `python lab/validate_dataset.py --samples 10`
2. **Training Metrics**: check `runs/detect/train/` for mAP50 > 0.85

### Production Verification
3. **Unit Tests**: `python -m pytest tests/ -v`
4. **End-to-End**: `python main.py --source <test_video> --show`
   - Verify staff boxes + brand labels
   - Verify Namaste detection + event logging
   - Check `output/greeting_events.jsonl`
