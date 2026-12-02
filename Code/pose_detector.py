import os
import urllib.request
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import config


POSE_CONNECTIONS = [
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),  # trunchi sus & brate
    (11, 23), (12, 24), (23, 24),                      # trunchi & bazin
    (23, 25), (25, 27), (27, 29), (27, 31), (29, 31),  # picior stang (L) + talpa
    (24, 26), (26, 28), (28, 30), (28, 32), (30, 32),  # picior drept (R) + talpa
]


class PoseDetector:

    def __init__(self, model_name=None, min_detection_confidence=0.5, min_tracking_confidence=0.5):
        selected = (model_name or config.DEFAULT_MODEL_NAME).strip().lower()
        if selected not in config.AVAILABLE_MODELS:
            valid_list = ", ".join(config.AVAILABLE_MODELS.keys())
            raise ValueError(f"Model necunoscut: '{selected}'. Modele disponibile: {valid_list}")

        self.model_name = selected
        model_cfg = config.AVAILABLE_MODELS[selected]
        self.model_path = os.path.join(config.MODELS_DIR, model_cfg["filename"])
        self.model_url = model_cfg["url"]
        self._ensure_model_exists()

        self.min_detection_confidence = min_detection_confidence
        self.min_tracking_confidence = min_tracking_confidence
        self.landmarker = None
        self.frame_idx = 0
        self.last_timestamp_ms = -1
        self._init_landmarker()

    def _ensure_model_exists(self):
        if not os.path.exists(self.model_path):
            print(f"[INFO] Se descarca modelul '{self.model_name}' in: {self.model_path} ...")
            urllib.request.urlretrieve(self.model_url, self.model_path)
            print("[INFO] Model descarcat cu succes.")

    def _init_landmarker(self):
        if self.landmarker is not None:
            self.landmarker.close()
        base_options = python.BaseOptions(model_asset_path=self.model_path)
        options = vision.PoseLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=self.min_detection_confidence,
            min_pose_presence_confidence=self.min_detection_confidence,
            min_tracking_confidence=self.min_tracking_confidence,
        )
        self.landmarker = vision.PoseLandmarker.create_from_options(options)
        self.frame_idx = 0
        self.last_timestamp_ms = -1

    def reset_video_state(self):
        self._init_landmarker()

    def _draw_skeleton(self, image, landmarks, w, h):
        pts = {}
        for idx, lm in enumerate(landmarks):
            if lm.visibility >= 0.25:
                pts[idx] = (int(lm.x * w), int(lm.y * h))

        for start_idx, end_idx in POSE_CONNECTIONS:
            if start_idx in pts and end_idx in pts:
                cv2.line(image, pts[start_idx], pts[end_idx], (0, 255, 255), 2, cv2.LINE_AA)

        for idx, pt in pts.items():
            if idx in [23, 25, 27, 29, 31]:
                color = (255, 100, 0)  # Stanga (L) - albastru
            elif idx in [24, 26, 28, 30, 32]:
                color = (0, 0, 255)    # Dreapta (R) - rosu
            else:
                color = (0, 255, 0)
            cv2.circle(image, pt, 4, color, -1, cv2.LINE_AA)

    def process_frame(self, frame, fps=30.0, draw=True):
        h, w, _ = frame.shape
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

        self.frame_idx += 1
        timestamp_ms = int(self.frame_idx * (1000.0 / max(fps, 1.0)))
        if timestamp_ms <= self.last_timestamp_ms:
            timestamp_ms = self.last_timestamp_ms + 1
        self.last_timestamp_ms = timestamp_ms

        results = self.landmarker.detect_for_video(mp_image, timestamp_ms)

        person_detected = False
        kpts_33 = None
        annotated_frame = frame.copy() if draw else frame

        if results.pose_landmarks and len(results.pose_landmarks) > 0:
            landmarks = results.pose_landmarks[0]
            core_indices = [11, 12, 23, 24, 25, 26, 27, 28]
            avg_vis = np.mean([landmarks[idx].visibility for idx in core_indices])

            if avg_vis >= config.CONF_THRESHOLD:
                person_detected = True
                kpts_33 = np.zeros((33, 3), dtype=np.float64)
                for i, lm in enumerate(landmarks):
                    kpts_33[i, 0] = lm.x * w
                    kpts_33[i, 1] = lm.y * h
                    kpts_33[i, 2] = lm.visibility

                if draw:
                    self._draw_skeleton(annotated_frame, landmarks, w, h)

        return person_detected, kpts_33, annotated_frame

    def close(self):
        if self.landmarker is not None:
            self.landmarker.close()
            self.landmarker = None