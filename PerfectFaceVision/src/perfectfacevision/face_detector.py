import threading
import time
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

class AsyncFaceDetector:
    """LIVE_STREAM detector. Keeps only the latest result to avoid queue buildup."""
    def __init__(self, config):
        if not config.model_path.is_file():
            raise FileNotFoundError(
                f"Modelo não encontrado: {config.model_path}. "
                "Coloca face_landmarker.task na pasta models/."
            )
        self._lock = threading.Lock()
        self._latest = None
        self._latest_timestamp = -1
        self._last_submitted = -1

        base = python.BaseOptions(model_asset_path=str(config.model_path))
        options = vision.FaceLandmarkerOptions(
            base_options=base,
            running_mode=vision.RunningMode.LIVE_STREAM,
            num_faces=config.max_faces,
            min_face_detection_confidence=config.detection_confidence,
            min_face_presence_confidence=config.presence_confidence,
            min_tracking_confidence=config.tracking_confidence,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
            result_callback=self._on_result,
        )
        self._detector = vision.FaceLandmarker.create_from_options(options)

    def _on_result(self, result, output_image, timestamp_ms):
        with self._lock:
            self._latest = result
            self._latest_timestamp = timestamp_ms

    def submit(self, frame_rgb):
        timestamp_ms = time.monotonic_ns() // 1_000_000
        if timestamp_ms <= self._last_submitted:
            timestamp_ms = self._last_submitted + 1
        self._last_submitted = timestamp_ms
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
        self._detector.detect_async(image, timestamp_ms)

    def get_latest(self):
        with self._lock:
            return self._latest, self._latest_timestamp

    def close(self):
        self._detector.close()
