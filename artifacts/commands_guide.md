# Greeting Detection V3 — Commands Guide

## 1. Project Setup

```bash
cd /Users/thrinesharigela/Algofusion/greeting-detection-v3
source /Users/thrinesharigela/Algofusion/.venv/bin/activate
pip install -r requirements.txt
```

## 2. Dataset Validation

```bash
# Draw bounding boxes on 10 random training images
python lab/validate_dataset.py --split train --samples 10

# Validate test split
python lab/validate_dataset.py --split test --samples 10

# Validate val split
python lab/validate_dataset.py --split val --samples 5
```

Output saved to: `output/validation/`

## 3. Model Training

### Local (slow, CPU)
```bash
python lab/train.py --epochs 100 --batch 16 --imgsz 640
```

### Kaggle (recommended, GPU)
1. Upload `yolo-staff-dataset/` as a Kaggle dataset
2. Create a new notebook, enable GPU
3. Copy cells from `lab/kaggle_train.ipynb`
4. Run all cells
5. Download `staff_det_yolov8s_v1.pt` → place in `models/`

## 4. Model Evaluation

```bash
# Evaluate on test split (default)
python lab/evaluate.py

# Evaluate on validation split
python lab/evaluate.py --split val

# Evaluate with a specific model
python lab/evaluate.py --model models/staff_det_yolov8s_v1.pt
```

Target: mAP50 ≥ 0.85

## 5. Run Pipeline

```bash
# Run with config.yaml settings
python main.py

# Run with webcam
python main.py --source 0

# Run with a video file
python main.py --source /path/to/video.mp4

# Run headless (no display window)
python main.py --source /path/to/video.mp4 --no-display

# Run with custom config
python main.py --config my_config.yaml
```

Press **q** or **ESC** to stop.

## 6. View Logs

```bash
# View greeting events
cat output/greeting_events.jsonl

# Pretty-print latest events
python -m json.tool --json-lines output/greeting_events.jsonl | tail -20
```

## 7. Git Workflow

```bash
# Check status
git status

# Stage and commit (atomic commits)
git add <files> && git commit -m "type: description"

# Commit prefixes
# fix:      — Bug fixes
# feat:     — New features
# lab:      — Training/experiment scripts
# docs:     — Documentation
# chore:    — Cleanup, config, gitignore
# refactor: — Code restructure

# View git log
git log --oneline -10
```

## Project Structure

```
greeting-detection-v3/
├── main.py                         # Pipeline entry point
├── config.yaml                     # Runtime config overrides
├── requirements.txt
├── models/
│   └── staff_det_yolov8s_v1.pt     # Trained YOLO weights
├── src/
│   ├── config.py                   # All configuration dataclasses
│   ├── video/video_processor.py    # Video ingestion + auto-reconnect
│   ├── detection/staff_detector.py # YOLO staff detection + ByteTrack
│   ├── gesture/pose_analyzer.py    # MediaPipe Pose Namaste detection
│   ├── greeting/greeting_tracker.py# Temporal smoothing + cooldown
│   └── utils/
│       ├── logger.py               # JSONL event logging
│       └── visualizer.py           # Bounding box + greeting overlay
├── lab/
│   ├── train.py                    # Local YOLO training
│   ├── evaluate.py                 # Model evaluation
│   ├── validate_dataset.py         # Visual label verification
│   └── kaggle_train.ipynb          # Kaggle GPU training notebook
└── output/
    ├── greeting_events.jsonl       # Greeting event log
    └── validation/                 # Annotated validation images
```
