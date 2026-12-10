from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

@dataclass
class FaceVisionConfig:
    camera_index: int = 0
    model_path: Path = ROOT / "models" / "face_landmarker.task"
    max_faces: int = 5
    detection_confidence: float = 0.6
    presence_confidence: float = 0.6
    tracking_confidence: float = 0.6
    inference_width: int = 640
    inference_height: int = 480
    mirror_camera: bool = True
    camera_width: int = 1280
    camera_height: int = 720
    max_missed_frames: int = 20
    max_match_distance: float = 0.18
    eye_closed_threshold: float = 0.65
    eye_closed_alert_seconds: float = 2.0
    focus_yaw_limit: float = 25.0
    focus_pitch_limit: float = 20.0
    window_name: str = "PerfectFaceVision | v1.2"
