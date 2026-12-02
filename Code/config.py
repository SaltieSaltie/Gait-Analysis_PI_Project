import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(BASE_DIR)

DATA_DIR = os.path.join(PROJECT_ROOT, "Data")
MODELS_DIR = os.path.join(PROJECT_ROOT, "Models")

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

AVAILABLE_MODELS = {
    "mediapipe-lite": {
        "suffix": "lite",
        "filename": "pose_landmarker_lite.task",
        "url": (
            "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
            "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
        ),
    },
    "mediapipe-full": {
        "suffix": "full",
        "filename": "pose_landmarker_full.task",
        "url": (
            "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
            "pose_landmarker_full/float16/latest/pose_landmarker_full.task"
        ),
    },
    "mediapipe-heavy": {
        "suffix": "heavy",
        "filename": "pose_landmarker_heavy.task",
        "url": (
            "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
            "pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task"
        ),
    },
}

DEFAULT_MODEL_NAME = "mediapipe-heavy"

CONF_THRESHOLD = 0.10

BUTTERWORTH_CUTOFF_HZ = 12.0
BUTTERWORTH_ORDER = 2

MAX_INTERP_GAP_FRAMES = 5

SAGITTAL_TRUNK_DIFF_RATIO = 99.0 / 1080.0

VALIDATED_12_PARAMS = [1, 3, 5, 7, 8, 9, 10, 11, 12, 13, 16, 17]

STATUS_COLORS = {
    "LOADING": (0, 165, 255),
    "READY": (0, 255, 0),
    "CAPTURING": (0, 0, 255),
    "LOG SAVED": (255, 255, 0),
}