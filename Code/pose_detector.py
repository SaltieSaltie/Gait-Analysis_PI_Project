import os
import urllib.request
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import config

# Conexiuni schelet MediaPipe (33 landmarks, inclusiv calcai 29/30 si varf 31/32)
POSE_CONNECTIONS = [
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),  # trunchi sus & brate
    (11, 23), (12, 24), (23, 24),                      # trunchi & bazin
    (23, 25), (25, 27), (27, 29), (27, 31), (29, 31),  # picior stang (L) + talpa
    (24, 26), (26, 28), (28, 30), (28, 32), (30, 32),  # picior drept (R) + talpa
]


def _ensure_model_exists():
    if not os.path.exists(config.MEDIAPIPE_MODEL_PATH):
        print(f"[INFO] Se descarca modelul MediaPipe PoseLandmarker in: {config.MEDIAPIPE_MODEL_PATH} ...")
        urllib.request.urlretrieve(config.MEDIAPIPE_MODEL_URL, config.MEDIAPIPE_MODEL_PATH)
        print("[INFO] Model descarcat cu succes.")


class PoseDetector:
    def __init__(self, min_detection_confidence=0.5, min_tracking_confidence=0.5):
        _ensure_model_exists()
        self.min_detection_confidence = min_detection_confidence
        self.min_tracking_confidence = min_tracking_confidence
        self.landmarker = None
        self.frame_idx = 0
        self.last_timestamp_ms = -1
        self._init_landmarker()

    def _init_landmarker(self):
        if self.landmarker is not None:
            self.landmarker.close()
        base_options = python.BaseOptions(model_asset_path=config.MEDIAPIPE_MODEL_PATH)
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
        """Reseteaza complet landmarker-ul si timestamp-urile la inceputul fiecarui videoclip nou."""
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
            # Evidentiem picioarele: albastru pt Stanga (L), rosu pt Dreapta (R)
            if idx in [23, 25, 27, 29, 31]:
                color = (255, 100, 0)
            elif idx in [24, 26, 28, 30, 32]:
                color = (0, 0, 255)
            else:
                color = (0, 255, 0)
            cv2.circle(image, pt, 4, color, -1, cv2.LINE_AA)

    def process_frame(self, frame, fps=30.0):
        """Returneaza (person_detected, kpts_33, annotated_frame), unde kpts_33 are shape (33, 3)."""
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
        annotated_frame = frame.copy()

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

                self._draw_skeleton(annotated_frame, landmarks, w, h)

        return person_detected, kpts_33, annotated_frame

    def close(self):
        if self.landmarker is not None:
            self.landmarker.close()
            self.landmarker = None