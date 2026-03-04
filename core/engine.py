import os
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import onnxruntime as ort
from dotenv import load_dotenv

load_dotenv()

MATCH_THRESHOLD = float(os.getenv("MATCH_THRESHOLD", "10.0"))
MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "facenet512.onnx")
REGISTRY_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "registry")


class FaceEngine:
    """MediaPipe detection + ONNX FaceNet512 embeddings."""

    def __init__(self):
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(
                f"Model not found at {MODEL_PATH}. "
                "Run: python scripts/download_model.py"
            )

        self._detector = mp.solutions.face_detection.FaceDetection(
            model_selection=0, min_detection_confidence=0.5
        )
        self._session = ort.InferenceSession(
            MODEL_PATH, providers=["CPUExecutionProvider"]
        )
        self._input_name = self._session.get_inputs()[0].name
        self._registry = self._load_registry()

        print(f"  [ENGINE] Loaded {len(self._registry)} face(s) from registry")

    def _load_registry(self) -> dict[str, np.ndarray]:
        registry = {}
        registry_path = Path(REGISTRY_DIR)
        if not registry_path.exists():
            return registry

        for img_path in registry_path.glob("*.jpg"):
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            embedding = self._get_embedding_from_image(img)
            if embedding is not None:
                name = img_path.stem
                registry[name] = embedding
                print(f"    > Registered: {name}")

        for img_path in registry_path.glob("*.png"):
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            embedding = self._get_embedding_from_image(img)
            if embedding is not None:
                name = img_path.stem
                registry[name] = embedding
                print(f"    > Registered: {name}")

        return registry

    def _get_embedding_from_image(self, img: np.ndarray) -> np.ndarray | None:
        """Detect the first face in an image and return its embedding."""
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        results = self._detector.process(rgb)

        if not results.detections:
            return None

        detection = results.detections[0]
        bbox = self._extract_bbox(img, detection)
        if bbox is None:
            return None

        return self._embed(img, bbox)

    def detect(self, frame: np.ndarray) -> list[tuple[int, int, int, int]]:
        """Detect faces in a frame. Returns list of (x, y, w, h) bboxes."""
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self._detector.process(rgb)

        if not results.detections:
            return []

        boxes = []
        for detection in results.detections:
            bbox = self._extract_bbox(frame, detection)
            if bbox:
                boxes.append(bbox)
        return boxes

    def identify(self, frame: np.ndarray, bbox: tuple[int, int, int, int]) -> str:
        """Identify a face against the registry. Returns name or 'Unknown'."""
        embedding = self._embed(frame, bbox)
        if embedding is None:
            return "Unknown"

        best_name = "Unknown"
        best_dist = float("inf")

        for name, ref_embedding in self._registry.items():
            dist = np.linalg.norm(embedding - ref_embedding)
            if dist < best_dist:
                best_dist = dist
                best_name = name

        if best_dist < MATCH_THRESHOLD:
            return best_name

        return "Unknown"

    def _embed(self, frame: np.ndarray, bbox: tuple[int, int, int, int]) -> np.ndarray | None:
        """Crop, preprocess, and extract a 512-d embedding."""
        x, y, w, h = bbox
        face_crop = frame[y : y + h, x : x + w]

        if face_crop.size == 0:
            return None

        face_rgb = cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB)
        face_resized = cv2.resize(face_rgb, (160, 160))

        # Normalize to [-1, 1] as expected by FaceNet
        face_input = (face_resized.astype(np.float32) - 127.5) / 128.0
        # Model expects NCHW: (batch, channels, height, width)
        face_input = np.transpose(face_input, (2, 0, 1))
        face_input = np.expand_dims(face_input, axis=0)

        result = self._session.run(None, {self._input_name: face_input})
        embedding = result[0][0]

        # L2 normalize the embedding
        norm = np.linalg.norm(embedding)
        if norm > 0:
            embedding = embedding / norm

        return embedding

    @staticmethod
    def _extract_bbox(
        frame: np.ndarray, detection
    ) -> tuple[int, int, int, int] | None:
        """Convert MediaPipe relative bbox to absolute pixel coordinates."""
        h, w, _ = frame.shape
        box = detection.location_data.relative_bounding_box

        x = max(int(box.xmin * w), 0)
        y = max(int(box.ymin * h), 0)
        bw = min(int(box.width * w), w - x)
        bh = min(int(box.height * h), h - y)

        if bw <= 0 or bh <= 0:
            return None

        return (x, y, bw, bh)
