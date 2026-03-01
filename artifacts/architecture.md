# Greeting Detection V3 — System Architecture

## Overview

This system detects petrol bunk staff uniforms (BPCL, HPCL, IOCL) and identifies Namaste greeting gestures in real-time video feeds. It combines **computer vision (YOLO)** for staff detection with **pose estimation (MediaPipe)** for gesture recognition.

## High-Level Architecture

```
┌──────────────┐     ┌──────────────────┐     ┌──────────────────┐
│  Video Feed  │ ──► │  Staff Detector   │ ──► │  Pose Analyzer   │
│  (Camera/    │     │  (YOLOv8s +       │     │  (MediaPipe Pose │
│   File/RTSP) │     │   ByteTrack)      │     │   + Geo Rules)   │
└──────────────┘     └──────────────────┘     └───────┬──────────┘
                                                      │
                     ┌──────────────────┐             │
                     │  Event Logger    │ ◄───────────┤
                     │  (JSONL)         │     ┌───────▼──────────┐
                     └──────────────────┘     │ Greeting Tracker │
                                              │ (Sliding Window  │
                     ┌──────────────────┐     │  + Cooldown)     │
                     │  Visualizer      │ ◄───┴──────────────────┘
                     │  (OpenCV Draw)   │
                     └──────────────────┘
```

## Project Structure

```
greeting-detection-v3/
├── main.py                              # Pipeline entry point
├── config.yaml                          # Runtime config overrides
├── requirements.txt                     # Python dependencies
├── .gitignore
│
├── models/
│   ├── staff_det_yolov8s_v1.pt          # Trained YOLO weights (22 MB)
│   └── pose_landmarker.task             # MediaPipe model (auto-downloaded)
│
├── src/                                 # Production pipeline
│   ├── config.py                        # 10 dataclass configs + YAML loader
│   ├── video/
│   │   └── video_processor.py           # Video ingestion + auto-reconnect
│   ├── detection/
│   │   └── staff_detector.py            # YOLO detection + ByteTrack + filters
│   ├── gesture/
│   │   └── pose_analyzer.py             # MediaPipe Pose + Namaste rules
│   ├── greeting/
│   │   └── greeting_tracker.py          # Temporal smoothing + cooldown
│   └── utils/
│       ├── logger.py                    # JSONL event logging
│       └── visualizer.py               # Bounding box + greeting overlays
│
├── lab/                                 # Training & evaluation (offline)
│   ├── train.py                         # Local YOLO training script
│   ├── evaluate.py                      # Model evaluation (mAP, precision, recall)
│   ├── validate_dataset.py              # Visual label verification
│   └── kaggle_train.ipynb               # Kaggle GPU training notebook
│
├── artifacts/                           # Project documentation
│   ├── Greeting_PRD.md
│   ├── commands_guide.md
│   └── implementation_plan.md
│
└── output/                              # Runtime outputs (gitignored)
    ├── greeting_events.jsonl            # Greeting event log
    └── validation/                      # Annotated sample images
```

## Module Details

### 1. `main.py` — Pipeline Orchestrator

Entry point that wires all modules together. Structured as 4 functions:

| Function | Responsibility |
|----------|---------------|
| `parse_args()` | CLI arguments: `--config`, `--source`, `--no-display` |
| `init_pipeline(config)` | Creates all module instances, returns a dict |
| `process_frame(frame, modules, ...)` | Runs 1 frame through the 4-stage pipeline |
| `run_pipeline(config, show_display)` | Main loop with FPS tracking + graceful shutdown |

---

### 2. `src/config.py` — Configuration Layer

**10 dataclasses** organized by pipeline stage:

| Dataclass | Controls |
|-----------|----------|
| `VideoConfig` | Source, resolution, FPS, reconnect behavior |
| `DetectionConfig` | Model path, confidence, class mapping |
| `PersonFilterConfig` | Min area, aspect ratio, crop height |
| `PoseConfig` | MediaPipe detection/tracking confidence |
| `NamasteThresholds` | Spatial rules (hand distance, chest level, etc.) |
| `NamasteConfidenceWeights` | Multi-factor scoring weights |
| `NamasteNormalization` | Score normalization divisors |
| `GreetingTrackerConfig` | Window size, confirmation ratio, cooldown |
| `LoggingConfig` | Log file path |
| `PipelineConfig` | Master config composing all above |

**Override chain**: `config.py defaults` → `config.yaml` → `CLI args`

---

### 3. `src/video/video_processor.py` — Video Ingestion

- **Inputs**: Webcam index (`0`), video file path, or RTSP/HTTP URL
- **Frame resize**: Scales to `process_width` (default 1280px) keeping aspect ratio
- **Auto-reconnect**: Enabled for streams (RTSP/HTTP), disabled for files
- **Buffer**: Size 1 = always grabs latest frame (no lag)

---

### 4. `src/detection/staff_detector.py` — Staff Detection

**Model**: Custom YOLOv8s trained on 3 classes (BPCL, HPCL, IOCL)

| Feature | Implementation |
|---------|---------------|
| Detection | `model.track()` — single call for detection + tracking |
| Tracking | ByteTrack (built into ultralytics) — assigns persistent IDs |
| NMS IoU | 0.45 (aggressive, prevents double boxes) |
| Person filter | Rejects tiny, non-portrait, or flat detections |
| Containment suppression | Removes smaller box if >60% inside a larger box |

**Output per detection**: `track_id`, `bbox`, `confidence`, `brand`, `crop`

---

### 5. `src/gesture/pose_analyzer.py` — Namaste Detection

**Model**: MediaPipe Pose Landmarker (33 body landmarks, auto-downloaded)

Uses **9 geometric checks** + **weighted confidence scoring**:

#### Geometric Checks (all must pass):
1. Shoulder visibility > 0.25
2. Upright posture (torso height > 0.5× shoulder width)
3. Hands together (wrist distance < 0.75× shoulder width)
4. Chest level (vertical offset from shoulders < 0.42)
5. Center alignment (horizontal offset < 0.45)
6. Below nose
7. **Hands above mid-torso** (rejects waist-level phone-holding)
8. **Elbows flared** (width > 0.6× shoulder width, rejects tucked elbows)
9. **Wrists raised** (at or above elbow level)

#### Weighted Confidence (0.0–1.0):
| Factor | Weight |
|--------|--------|
| Wrist closeness | 50% |
| Chest level | 20% |
| Center alignment | 12% |
| Wrist visibility | 10% |
| Elbow alignment | 8% |
| Wrists raised bonus | +8% |
| Strong match bonus | +6% |
| Above nose penalty | ×0.6 |

**Minimum confidence**: 0.55 to confirm a Namaste.

---

### 6. `src/greeting/greeting_tracker.py` — Temporal Smoothing

Prevents false positives and duplicate events using 3 mechanisms:

| Mechanism | Default | What It Does |
|-----------|---------|-------------|
| Sliding window | 4 frames | Checks last 4 frames for Namaste ratio |
| Confirmation ratio | 50% | Need 2/4 frames to confirm greeting |
| Cooldown | 5 seconds | After confirming, ignore same person for 5s |
| Max duration | 2.5s (~62 frames) | If "Namaste" held >2.5s, it's phone/tool → suppress |

---

### 7. `src/utils/logger.py` — Event Logging

Append-only **JSONL** (one JSON object per line):
```json
{"timestamp": "2026-03-01 17:30:00", "track_id": 3, "brand": "IOCL", "peak_confidence": 0.815}
```

---

### 8. `src/utils/visualizer.py` — Visual Overlays

| Element | Description |
|---------|-------------|
| Bounding box | Brand-colored (BPCL=orange, HPCL=blue, IOCL=red) |
| Greeting state | Box turns **green** with "GREETING" label during active Namaste |
| Info bar | FPS + frame count at bottom-left |

---

## Models Used

| Model | Type | Purpose | Size |
|-------|------|---------|------|
| `staff_det_yolov8s_v1.pt` | Custom YOLOv8s | Staff uniform detection + brand classification | ~22 MB |
| `pose_landmarker_full.task` | MediaPipe Pose | 33-point body pose estimation | ~13 MB |

## Lab Pipeline (Offline)

| Script | Purpose | Environment |
|--------|---------|-------------|
| `validate_dataset.py` | Draw YOLO boxes on samples for visual check | Local |
| `train.py` | YOLOv8s transfer learning (epochs=100, patience=15) | Local / Kaggle |
| `evaluate.py` | Test split metrics (mAP50, precision, recall) | Local |
| `kaggle_train.ipynb` | GPU training notebook | Kaggle |

**Current model performance** (test split, 161 images):

| Metric | Score |
|--------|-------|
| mAP50 | 0.868 -> (target ≥ 0.85) |
| Precision | 0.864 |
| Recall | 0.810 |
| mAP50-95 | 0.609 |
