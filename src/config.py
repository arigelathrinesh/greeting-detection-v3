#All configuration dataclasses.
#Supports YAML file overrides and CLI argument overrides.

from dataclasses import dataclass, field

#  VIDEO INGESTION

@dataclass
class VideoConfig:
    """Video source and processing settings."""
    source: str = "0"                       # Webcam index, file path, or RTSP URL
    process_width: int = 1280               # Resize frame width (keeps aspect ratio)
    target_fps: int = 25                    # Target FPS for processing
    reconnect_on_failure: bool = True       # Auto-reconnect on stream drop
    reconnect_delay_seconds: float = 5.0    # Delay before reconnection attempt
    buffer_size: int = 1                    # Frame buffer size (1 = latest frame only)


#  STAFF DETECTION (Custom YOLO)

@dataclass
class DetectionConfig:
    """Custom YOLO staff detection settings."""
    model_path: str = "models/staff_det_yolov8s_v1.pt"
    confidence: float = 0.25                # Minimum detection confidence
    staff_classes: list = field(default_factory=lambda: [
        "bpcl-staff", "hpcl-staff", "iocl-staff"
    ])
    brand_map: dict = field(default_factory=lambda: {
        "bpcl-staff": "BPCL",
        "hpcl-staff": "HPCL",
        "iocl-staff": "IOCL",
    })


@dataclass
class PersonFilterConfig:
    """Filters to reject bad detections (too small, wrong shape)."""
    min_area_ratio: float = 0.0005          # Minimum box area / frame area
    min_aspect_ratio: float = 0.90          # Minimum height / width (portrait)
    min_crop_height: int = 40               # Minimum crop height in pixels


#  POSE ESTIMATION (MediaPipe)

@dataclass
class PoseConfig:
    """MediaPipe Pose Landmarker settings."""
    model_complexity: int = 1               # 0=lite, 1=full, 2=heavy
    min_detection_confidence: float = 0.35
    min_tracking_confidence: float = 0.35
    static_image_mode: bool = True          # True = per-crop (not video tracking)

    # Key landmark indices (of 33 total)
    landmark_indices: dict = field(default_factory=lambda: {
        "left_wrist": 15,
        "right_wrist": 16,
        "left_elbow": 13,
        "right_elbow": 14,
        "left_shoulder": 11,
        "right_shoulder": 12,
        "nose": 0,
    })


#  NAMASTE DETECTION THRESHOLDS

@dataclass
class NamasteThresholds:
    """Spatial thresholds for Namaste gesture detection.
    All distances are normalized by shoulder width.
    """
    shoulder_visibility_min: float = 0.25   # Min visibility for shoulders
    hand_distance_max: float = 0.75         # Max wrist-to-wrist distance
    elbow_distance_max: float = 1.45        # Max elbow-to-elbow distance
    chest_level_max: float = 0.42           # Max vertical offset from shoulders
    center_offset_max: float = 0.45         # Max horizontal offset from center
    nose_offset_min: float = 0.01           # Hands must be below nose by this
    folded_arm_threshold: float = -0.05     # Wrist below elbow tolerance


@dataclass
class NamasteConfidenceWeights:
    """Weights for multi-factor Namaste confidence scoring.
    Total base weights should sum to ~1.0.
    """
    closeness: float = 0.50                 # 50% — how close wrists are
    chest_level: float = 0.20              # 20% — hands at chest height
    center_alignment: float = 0.12         # 12% — hands centered between shoulders
    elbow_alignment: float = 0.08          #  8% — elbows close together
    wrist_visibility: float = 0.10         # 10% — MediaPipe landmark confidence

    # Bonuses and penalties
    folded_arms_bonus: float = 0.08        # +8% if both arms clearly folded
    strong_match_bonus: float = 0.06       # +6% if all primary checks pass
    above_nose_penalty: float = 0.6        # x0.6 multiplier if hands above nose


@dataclass
class NamasteNormalization:
    """Divisors for normalizing confidence sub-scores to 0–1 range."""
    hand_distance_divisor: float = 0.85
    chest_level_divisor: float = 0.46
    center_offset_divisor: float = 0.50
    elbow_distance_divisor: float = 1.55


#  GREETING TRACKER

@dataclass
class GreetingTrackerConfig:
    """Temporal smoothing and debouncing for greeting confirmation."""
    smoothing_window: int = 4               # Sliding window size (in frames)
    confirmation_ratio: float = 0.50        # Ratio of Namaste frames to confirm
    cooldown_seconds: int = 5               # After greeting, ignore same person for N sec


#  LOGGING

@dataclass
class LoggingConfig:
    """Event logging settings."""
    log_path: str = "output/greeting_events.jsonl"


#  MASTER CONFIG

@dataclass
class PipelineConfig:
    """Master configuration composing all sub-configs."""
    video: VideoConfig = field(default_factory=VideoConfig)
    detection: DetectionConfig = field(default_factory=DetectionConfig)
    person_filter: PersonFilterConfig = field(default_factory=PersonFilterConfig)
    pose: PoseConfig = field(default_factory=PoseConfig)
    namaste_thresholds: NamasteThresholds = field(default_factory=NamasteThresholds)
    namaste_weights: NamasteConfidenceWeights = field(default_factory=NamasteConfidenceWeights)
    namaste_norm: NamasteNormalization = field(default_factory=NamasteNormalization)
    greeting_tracker: GreetingTrackerConfig = field(default_factory=GreetingTrackerConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)


def load_config(yaml_path: str = None) -> PipelineConfig:
    """Load configuration with optional YAML overrides.

    Args:
        yaml_path: Path to a YAML config file. If None, uses all defaults.

    Returns:
        PipelineConfig with defaults overridden by YAML values.
    """
    config = PipelineConfig()

    if yaml_path is None:
        return config

    import yaml
    import os

    if not os.path.exists(yaml_path):
        print(f"[WARN] Config file not found: {yaml_path} — using defaults.")
        return config

    with open(yaml_path, "r") as f:
        overrides = yaml.safe_load(f) or {}

    # Apply overrides to matching dataclass fields
    section_map = {
        "video": config.video,
        "detection": config.detection,
        "person_filter": config.person_filter,
        "pose": config.pose,
        "namaste_thresholds": config.namaste_thresholds,
        "namaste_weights": config.namaste_weights,
        "namaste_norm": config.namaste_norm,
        "greeting_tracker": config.greeting_tracker,
        "logging": config.logging,
    }

    for section_name, section_obj in section_map.items():
        if section_name in overrides and isinstance(overrides[section_name], dict):
            for key, value in overrides[section_name].items():
                if hasattr(section_obj, key):
                    setattr(section_obj, key, value)
                else:
                    print(f"[WARN] Unknown config key: {section_name}.{key}")

    return config
