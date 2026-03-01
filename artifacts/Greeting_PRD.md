# Product Requirements Document — Greeting Detection V3

**Project**: Automated Staff Greeting Detection System  
**Version**: 3.0  
**Author**: Thrinesh  
**Date**: 2026-02-27  
**Target Environment**: Petrol Bunk Forecourt

---

## 1. Objective

Build a real-time computer vision pipeline that:
1. **Detects** petrol bunk staff in video feeds using a custom-trained YOLO model
2. **Classifies** staff by uniform brand (BPCL, HPCL, IOCL) in the same detection pass
3. **Tracks** individual staff members across frames using ByteTrack
4. **Analyzes** body posture via MediaPipe Pose to identify Namaste greeting gestures
5. **Logs** confirmed greeting events with timestamps, staff IDs, and brand identity

---

## 2. Scope

### In-Scope
| Feature | Description |
|---------|-------------|
| Staff Detection + Classification | Single-stage YOLO model trained on **3 staff-only classes** detects and classifies staff by brand simultaneously |
| Object Tracking | ByteTrack assigns persistent IDs to each staff member across frames |
| Gesture Detection | MediaPipe Pose identifies Namaste gestures from upper-body landmarks |
| Temporal Smoothing | Sliding window debounce prevents false triggers and duplicate events |
| Event Logging | JSONL-based event log with timestamp, track ID, brand, and confidence |
| Live Visualization | Annotated video feed with bounding boxes, brand labels, and greeting banners |
| Multi-Source Input | Webcam, video file, or RTSP/HTTP stream |

### Out-of-Scope
- Customer detection or tracking
- Facial recognition of individual staff members
- Audio/voice greeting detection
- Cloud deployment or API serving
- Dashboard / web UI for analytics
- Multiple camera synchronization

---

## 3. System Architecture

```mermaid
flowchart TD
    A[Video Source<br/>Webcam / RTSP / File] --> B[Frame Ingestion<br/>OpenCV VideoCapture]
    B --> C[Staff Detection + Classification<br/>Custom YOLOv8 · 4 classes]
    C --> D[Object Tracking<br/>ByteTrack · Persistent IDs]
    D --> E[Person Crop Extraction]
    E --> F[Pose Estimation<br/>MediaPipe Pose Landmarker]
    F --> G[Namaste Geometry Check<br/>Weighted Confidence Score]
    G --> H[Greeting Tracker<br/>Sliding Window + Cooldown]
    H --> I[Event Logger<br/>JSONL Output]
    H --> J[Visualizer<br/>Annotated Video + Banners]
```

### Key Design Decisions

| Decision | Rationale |
|----------|-----------|
| **Single-stage YOLO** over two-stage (YOLO + EfficientNet) | Eliminates latency of a second classifier. Dataset has 1,610 images labeled with only staff classes. The `person` class in Roboflow was an artifact with zero actual labels. |
| **MediaPipe Pose** over Hand Landmarker | Hands are often occluded or blurred in CCTV footage. Upper-body pose landmarks (wrists, elbows, shoulders) are detectable even at low resolution. |
| **Weighted confidence scoring** | Multi-factor approach (closeness, chest-level, centering, elbow alignment, wrist visibility) dramatically reduces false positives vs. simple threshold. |
| **ByteTrack** for tracking | Lightweight, integrated into `ultralytics`, handles occlusion and re-identification well enough for single-camera deployment. |
| **JSONL** for event logging | Append-only, human-readable, easy to ingest into Pandas/Spark/ELK without database overhead. |

---

## 4. Technical Specifications

| Specification | Value |
|---------------|-------|
| Language | Python 3.12+ |
| Core Libraries | `ultralytics`, `mediapipe`, `opencv-python`, `numpy`, `PyYAML` |
| Model Architecture | YOLOv8s (fine-tuned on custom 3-class staff dataset) |
| Classes | `bpcl-staff`, `hpcl-staff`, `iocl-staff` |
| Pose Engine | MediaPipe Pose Landmarker (Full, float16) |
| Input Resolution | Minimum 720p, processed at configurable width (default 1280px) |
| Min Hardware | GPU: NVIDIA GTX 1060+ or Apple M1+ (MPS). CPU-only possible at reduced FPS. |
| Target FPS | ≥ 15 FPS end-to-end on mid-tier GPU |

---

## 5. Training Data

| Property | Value |
|----------|-------|
| Source | `yolo-staff-dataset/` — manually labeled Roboflow export |
| Total Images | 1,610 |
| Format | YOLO TXT (normalized `class cx cy w h`) |
| Classes | 3 — `bpcl-staff` (0), `hpcl-staff` (1), `iocl-staff` (2) |
| Augmentation | Already applied before Roboflow upload (no further augmentation needed) |
| Split | Train 70% / Validation 20% / Test 10% |

---

## 6. Pipeline Stages — Detailed

### Stage 1: Video Ingestion
- OpenCV `VideoCapture` with configurable source
- Auto-reconnect on RTSP/HTTP stream failure (configurable delay)
- Resize frames to `process_width` maintaining aspect ratio
- Single-frame buffer to minimize latency

### Stage 2: Staff Detection + Classification
- Custom YOLOv8s model runs `model.track()` combining detection + ByteTrack
- Outputs per-detection: `track_id`, `bbox (x1,y1,x2,y2)`, [confidence](file:///Users/thrinesharigela/Algofusion/greeting-v2/src/gesture/namaste_detector.py#157-184), `class_name`
- Filters applied: minimum area ratio, aspect ratio (portrait), minimum crop height
- Class mapping: `bpcl-staff` → `BPCL`, `hpcl-staff` → `HPCL`, `iocl-staff` → `IOCL`
- Model only detects staff — no generic `person` class in the model

### Stage 3: Pose Analysis (per staff crop)
- Crop person region from frame using detection bbox
- Run MediaPipe Pose Landmarker on cropped image
- Extract key landmarks: wrists (15, 16), elbows (13, 14), shoulders (11, 12), nose (0)
- Namaste detection heuristics:
  - **Hands together**: wrist distance / shoulder width < threshold
  - **Chest level**: hand Y ≈ shoulder Y
  - **Centered**: hand X ≈ shoulder midpoint X
  - **Below nose**: hand Y > nose Y
  - **Arms folded**: wrists below or near elbows
- Weighted confidence output: 0.0 – 1.0

### Stage 4: Greeting Tracker (per track)
- Maintains per-track sliding window of gesture results
- Greeting confirmed when `namaste_ratio > confirmation_ratio` within `smoothing_window` frames
- Cooldown period prevents re-triggering for same `track_id` within `cooldown_seconds`
- Emits `GreetingEvent` on confirmation

### Stage 5: Output
- **JSONL log**: each event appended as `{"timestamp", "track_id", "brand", "confidence"}`
- **Visualization**: bounding boxes with brand labels, "🙏 Greeting Detected!" banner
- **Video output**: auto-saved to `output/` with sequential numbering

---

## 7. Success Metrics (KPIs)

| Metric | Target | Measurement |
|--------|--------|-------------|
| YOLO mAP50 | > 85% | Ultralytics validation on held-out test set |
| YOLO mAP50-95 | > 60% | Ultralytics validation on held-out test set |
| End-to-End Latency | < 60ms per frame | `time.time()` around full pipeline per frame |
| Greeting False Positive Rate | < 5% | Manual review of 100+ annotated frames |
| Greeting True Positive Rate | > 80% | Manual review with ground-truth Namaste clips |
| Pipeline FPS | ≥ 15 FPS | Measured on target hardware |

---

## 8. Constraints & Assumptions

### Constraints
- Single camera deployment (no multi-camera sync)
- Relies on visible upper body — full occlusion cannot be handled
- MediaPipe Pose requires minimum ~80px person crop height
- YOLO confidence may degrade in poor lighting, rain, or night conditions

### Assumptions
- Staff wear identifiable brand uniforms during shifts
- Camera is positioned to capture upper body of staff at the forecourt
- The `yolo-staff-dataset/` labels are accurate and representative of production conditions
- Python runtime has access to GPU (CUDA or MPS) for real-time performance

---

## 9. Delivery Timeline

| Phase | Deliverable | Est. Effort |
|-------|-------------|-------------|
| Phase 1 | Project skeleton, environment setup | Step 1 |
| Phase 2 | Dataset validation + augmentation | Step 2 |
| Phase 3 | YOLO training + evaluation | Step 3 |
| Phase 4 | Real-time pipeline (all 8 modules) | Steps 4–8 |
| Phase 5 | Testing + verification | Step 9 |
