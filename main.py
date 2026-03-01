# Greeting Detection Pipeline — Main Entry Point
# Orchestrates: Video → Detection → Pose → Greeting Tracker → Logger

import argparse
import time
import cv2

from src.config import load_config
from src.video.video_processor import VideoProcessor
from src.detection.staff_detector import StaffDetector
from src.gesture.pose_analyzer import PoseAnalyzer
from src.greeting.greeting_tracker import GreetingTracker
from src.utils.logger import EventLogger
from src.utils.visualizer import Visualizer


def parse_args():
    parser = argparse.ArgumentParser(description="Greeting Detection Pipeline")
    parser.add_argument("--config", type=str, default="config.yaml",
                        help="Path to config.yaml")
    parser.add_argument("--source", type=str, default=None,
                        help="Override video source (webcam index, file, or RTSP URL)")
    parser.add_argument("--no-display", action="store_true",
                        help="Disable live video display (for headless mode)")
    return parser.parse_args()


def init_pipeline(config):
    """Initialize all pipeline modules and return them as a dict."""
    print("[INIT] Loading video source...")
    video = VideoProcessor(config.video)

    print("[INIT] Loading YOLO staff detector...")
    detector = StaffDetector(config.detection, config.person_filter)

    print("[INIT] Loading MediaPipe Pose analyzer...")
    analyzer = PoseAnalyzer(
        config.pose,
        config.namaste_thresholds,
        config.namaste_weights,
        config.namaste_norm,
    )

    print("[INIT] Setting up greeting tracker...")
    tracker = GreetingTracker(config.greeting_tracker, source_fps=video.fps)

    print("[INIT] Opening event logger...")
    logger = EventLogger(config.logging)

    print("[INIT] Ready!")
    return {
        "video": video,
        "detector": detector,
        "analyzer": analyzer,
        "tracker": tracker,
        "logger": logger,
        "visualizer": Visualizer(),
    }


def process_frame(frame, modules, frame_count, show_display):
    """Run one frame through the full pipeline.

    Returns:
        True to continue, False to stop (user pressed q/ESC).
    """
    detector = modules["detector"]
    analyzer = modules["analyzer"]
    tracker = modules["tracker"]
    logger = modules["logger"]
    visualizer = modules["visualizer"]

    # Stage 1: Staff detection + tracking
    staff_detections = detector.detect(frame)

    # Stage 2: Pose analysis on each staff crop
    namaste_detections = analyzer.detect_batch(staff_detections)

    # Stage 3: Greeting confirmation
    active_ids = {d["track_id"] for d in staff_detections}
    tracker.cleanup(active_ids)
    events = tracker.update(staff_detections, namaste_detections, frame_count)

    # Stage 4: Log confirmed events
    for event in events:
        logger.log(event)
        print(f"[GREETING] #{event.track_id} {event.brand} (conf: {event.peak_confidence})")

    # Draw overlays
    if show_display:
        greeting_ids = {d["track_id"] for d in namaste_detections}
        visualizer.draw_detections(frame, staff_detections, greeting_ids)
        return frame

    return frame


def run_pipeline(config, show_display):
    """Main pipeline loop."""
    modules = init_pipeline(config)
    video = modules["video"]
    visualizer = modules["visualizer"]

    frame_count = 0
    fps_counter = 0
    fps_timer = time.time()
    display_fps = 0.0

    try:
        while True:
            success, frame = video.read()
            if not success:
                print("[PIPELINE] No more frames. Exiting.")
                break

            frame_count += 1
            frame = process_frame(frame, modules, frame_count, show_display)

            if show_display:
                fps_counter += 1
                elapsed = time.time() - fps_timer
                if elapsed >= 1.0:
                    display_fps = fps_counter / elapsed
                    fps_counter = 0
                    fps_timer = time.time()

                visualizer.draw_info(frame, display_fps, frame_count)
                cv2.imshow("Greeting Detection v3", frame)

                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    print("[PIPELINE] User exit.")
                    break

    except KeyboardInterrupt:
        print("\n[PIPELINE] Interrupted.")

    finally:
        video.release()
        modules["analyzer"].close()
        modules["logger"].close()
        cv2.destroyAllWindows()
        print(f"[DONE] Processed {frame_count} frames.")


def main():
    args = parse_args()
    config = load_config(args.config)

    if args.source:
        config.video.source = args.source

    print("=" * 50)
    print("  Greeting Detection Pipeline v3")
    print("=" * 50)
    print(f"  Source     : {config.video.source}")
    print(f"  Model      : {config.detection.model_path}")
    print(f"  Display    : {'OFF' if args.no_display else 'ON'}")
    print("=" * 50)

    run_pipeline(config, show_display=not args.no_display)


if __name__ == "__main__":
    main()
