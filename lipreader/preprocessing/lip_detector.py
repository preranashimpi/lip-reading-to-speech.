"""
preprocessing/lip_detector.py
------------------------------
Wraps MediaPipe Face Mesh to:
  1. Detect a face in a frame
  2. Locate lip landmarks
  3. Compute a tight bounding box around the lips (with padding)
  4. Crop + resize that region to a fixed size for the CNN front-end

This is used both live (webcam) and offline (dataset preprocessing),
so it's kept dependency-free of Streamlit/torch.
"""

import cv2
import numpy as np
import mediapipe as mp

import config
from utils.logger import get_logger

logger = get_logger(__name__)


class LipDetector:
    """Detects and crops the lip region from a video frame using MediaPipe Face Mesh."""

    def __init__(self):
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(**config.FACE_MESH_CONFIG)
        self.lip_ids = config.LIP_LANDMARK_IDS
        logger.info("LipDetector initialized (MediaPipe Face Mesh).")

    def _get_lip_bbox(self, landmarks, frame_w, frame_h):
        """Compute a padded bounding box (x1, y1, x2, y2) around lip landmarks."""
        xs, ys = [], []
        for idx in self.lip_ids:
            lm = landmarks[idx]
            xs.append(lm.x * frame_w)
            ys.append(lm.y * frame_h)

        x_min, x_max = min(xs), max(xs)
        y_min, y_max = min(ys), max(ys)

        box_w = x_max - x_min
        box_h = y_max - y_min
        pad_x = box_w * config.LIP_PADDING_RATIO
        pad_y = box_h * config.LIP_PADDING_RATIO

        x1 = max(0, int(x_min - pad_x))
        y1 = max(0, int(y_min - pad_y))
        x2 = min(frame_w, int(x_max + pad_x))
        y2 = min(frame_h, int(y_max + pad_y))

        return x1, y1, x2, y2

    def process_frame(self, frame_bgr):
        """
        Run face mesh detection on a single BGR frame.

        Returns:
            dict with keys:
                'found' (bool): whether a face/lip region was detected
                'lip_crop' (np.ndarray or None): grayscale, resized lip crop
                'bbox' (tuple or None): (x1, y1, x2, y2) in original frame coords
                'landmarks' (list or None): raw lip landmark pixel coords, for drawing
        """
        frame_h, frame_w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb)

        if not results.multi_face_landmarks:
            return {"found": False, "lip_crop": None, "bbox": None, "landmarks": None}

        landmarks = results.multi_face_landmarks[0].landmark
        x1, y1, x2, y2 = self._get_lip_bbox(landmarks, frame_w, frame_h)

        if x2 <= x1 or y2 <= y1:
            return {"found": False, "lip_crop": None, "bbox": None, "landmarks": None}

        lip_region = frame_bgr[y1:y2, x1:x2]
        lip_gray = cv2.cvtColor(lip_region, cv2.COLOR_BGR2GRAY)
        lip_resized = cv2.resize(
            lip_gray, (config.LIP_IMG_WIDTH, config.LIP_IMG_HEIGHT),
            interpolation=cv2.INTER_AREA
        )

        # Pixel coords of lip landmarks (useful for drawing an overlay in the UI)
        px_landmarks = [
            (int(landmarks[i].x * frame_w), int(landmarks[i].y * frame_h))
            for i in self.lip_ids
        ]

        return {
            "found": True,
            "lip_crop": lip_resized,
            "bbox": (x1, y1, x2, y2),
            "landmarks": px_landmarks,
        }

    def close(self):
        self.face_mesh.close()
        logger.info("LipDetector closed.")
