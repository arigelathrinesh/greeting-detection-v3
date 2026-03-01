# Greeting Detection V3 — Workflow

## Complete Pipeline Flow

```
┌─────────────────────────────────────────────────────────────────────┐
│                        FRAME-BY-FRAME LOOP                         │
│                                                                     │
│  ┌──────────┐    ┌──────────────┐    ┌──────────────┐              │
│  │  Video    │──►│  YOLO Staff  │──►│  Pose         │              │
│  │  Read +   │   │  Detection + │   │  Analyzer     │              │
│  │  Resize   │   │  ByteTrack   │   │  (per crop)   │              │
│  └──────────┘    └──────┬───────┘   └──────┬────────┘              │
│                         │                   │                       │
│                staff_detections      namaste_detections             │
│                         │                   │                       │
│                         ▼                   ▼                       │
│                  ┌──────────────────────────────────┐               │
│                  │  Greeting Tracker                │               │
│                  │  • Sliding window (4 frames)     │               │
│                  │  • Confirmation ratio (50%)      │               │
│                  │  • Max duration filter (2.5s)    │               │
│                  │  • Cooldown debounce (5s)        │               │
│                  └──────────────┬───────────────────┘               │
│                                │                                    │
│                         confirmed_events                            │
│                                │                                    │
│                    ┌───────────┼───────────┐                        │
│                    ▼           ▼           ▼                        │
│              ┌──────────┐ ┌────────┐ ┌───────────┐                 │
│              │  Logger  │ │ Print  │ │ Visualizer│                 │
│              │  (JSONL) │ │ Event  │ │ (Draw)    │                 │
│              └──────────┘ └────────┘ └───────────┘                 │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

---

## Stage-by-Stage Breakdown

### Stage 1: Video Ingestion

**File**: `src/video/video_processor.py`

```
Input Source ──► OpenCV VideoCapture ──► Resize to 1280px ──► BGR Frame
```

| Step | What Happens |
|------|-------------|
| Open source | Webcam (`0`), file path, or RTSP URL |
| Read frame | Grabs latest frame (buffer=1, no lag) |
| Resize | Scale to `process_width` keeping aspect ratio |
| Failure handling | Files → stop. Streams → auto-reconnect after 5s |

---

### Stage 2: Staff Detection + Tracking

**File**: `src/detection/staff_detector.py`

```
BGR Frame ──► YOLO model.track() ──► Raw Boxes ──► Filters ──► Clean Detections
```

| Step | What Happens |
|------|-------------|
| YOLO inference | Detects all 3 staff classes in one pass |
| ByteTrack | Assigns persistent track IDs across frames |
| NMS (IoU=0.45) | Merges overlapping boxes aggressively |
| Person filter | Rejects boxes that are too small, too flat, or non-portrait |
| Containment suppression | If a smaller box is >60% inside a larger box, keeps only the larger one |

**Output**: List of `{track_id, bbox, confidence, brand, crop}`

---

### Stage 3: Pose Analysis (Namaste Detection)

**File**: `src/gesture/pose_analyzer.py`

```
Staff Crop ──► MediaPipe Pose ──► 33 Landmarks ──► Geometric Checks ──► Confidence Score
```

For **each detected staff member**, this stage:

1. **Extracts the crop** from the frame using the bounding box
2. **Runs MediaPipe Pose** to get 33 body landmarks
3. **Applies geometric filters** (all must pass):

   | Filter | Purpose |
   |--------|---------|
   | Upright posture | Rejects bent-over workers |
   | Hands together | Wrists close to each other |
   | Chest level | Hands near shoulder height |
   | Center alignment | Hands centered between shoulders |
   | Below nose | Hands lower than face |
   | Hands above mid-torso | Rejects waist-level hand positions (phone use) |
   | Elbows flared | Elbows spread outward (rejects tucked phone elbows) |
   | Wrists raised | Wrists at or above elbow height |

4. **Computes weighted confidence** (0.0–1.0) using 5 factors + bonuses
5. **Threshold**: Only scores ≥ 0.55 are accepted as Namaste

---

### Stage 4: Greeting Confirmation

**File**: `src/greeting/greeting_tracker.py`

```
Namaste Detections ──► Per-Track Window ──► Ratio Check ──► Duration Filter ──► Cooldown ──► Event
```

This stage prevents false positives through **4 layers of filtering**:

| Layer | Mechanism | Effect |
|-------|-----------|--------|
| 1. Sliding window | Last 4 frames per track_id | Smooths single-frame noise |
| 2. Confirmation ratio | ≥50% of window must be Namaste | Requires consistency |
| 3. Max duration | If >62 consecutive Namaste frames (~2.5s) → suppress | Rejects phone-holding |
| 4. Cooldown | After confirming, ignore same person for 5 seconds | Prevents duplicate events |

**Output**: `GreetingEvent(timestamp, track_id, brand, peak_confidence)`

---

### Stage 5: Logging + Visualization

**Files**: `src/utils/logger.py`, `src/utils/visualizer.py`

- **Logger**: Appends each event as a JSON line to `output/greeting_events.jsonl`
- **Visualizer**: Draws on the frame:
  - Brand-colored bounding boxes (BPCL=orange, HPCL=blue, IOCL=red)
  - Green box + "GREETING" label when actively greeting
  - FPS + frame count info bar

---

## Configuration Flow

```
Default values (src/config.py)
        │
        ▼
Override with config.yaml (if present)
        │
        ▼
Override with CLI args (--source, --no-display)
        │
        ▼
Final PipelineConfig used by all modules
```

Modify only `config.yaml` for deployment. Never edit `src/config.py` for runtime changes.

---

## Lab Workflow (Model Training)

```
1. Prepare Dataset
   └── YOLO format: images/ + labels/ with train/val/test splits
   └── Validate: python lab/validate_dataset.py

2. Train Model
   └── Local:  python lab/train.py
   └── Kaggle: Upload dataset → run kaggle_train.ipynb → download .pt

3. Evaluate Model
   └── python lab/evaluate.py
   └── Target: mAP50 ≥ 0.85

4. Deploy Weights
   └── Copy .pt file to models/staff_det_yolov8s_v1.pt
```

---

## Runtime Workflow

```
1. Set video source in config.yaml
2. Run: python main.py
3. Press 'q' or ESC to stop
4. View logs: cat output/greeting_events.jsonl
```

---

## False Positive Prevention Summary

The system uses **7 layers of defense** against false detections:

| Layer | Stage | What It Catches |
|-------|-------|----------------|
| Detection confidence (≥0.40) | Stage 2 | Low-confidence detections |
| Person filter | Stage 2 | Tiny/malformed bounding boxes |
| Containment suppression | Stage 2 | Duplicate boxes on same person |
| Upright posture check | Stage 3 | Bent-over workers |
| Elbow flare + mid-torso height | Stage 3 | Phone use, money counting |
| Gesture confidence (≥0.55) | Stage 3 | Ambiguous hand positions |
| Max duration filter (2.5s) | Stage 4 | Prolonged static hand positions |
