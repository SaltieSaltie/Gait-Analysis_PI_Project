import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(BASE_DIR)

DATA_DIR = os.path.join(PROJECT_ROOT, "Data")
MODELS_DIR = os.path.join(PROJECT_ROOT, "Models")

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

MEDIAPIPE_MODEL_PATH = os.path.join(MODELS_DIR, "pose_landmarker_full.task")
MEDIAPIPE_MODEL_URL = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task"

# Prag minim de vizibilitate (articolul foloseste 0.1 inainte de interpolare)
CONF_THRESHOLD = 0.15

# Parametri filtru Butterworth (Sectiunea 2.1.1 din articol)
BUTTERWORTH_CUTOFF_HZ = 12.0
BUTTERWORTH_ORDER = 2
MAX_INTERP_GAP_FRAMES = 5

# Prag diferenta lungime trunchi pentru clasificare Sagittal vs Coronal (scalat la 1080p)
SAGITTAL_TRUNK_DIFF_RATIO = 99.0 / 1080.0

STATUS_COLORS = {
    "LOADING": (0, 165, 255),
    "READY": (0, 255, 0),
    "CAPTURING": (0, 0, 255),
    "LOG SAVED": (255, 255, 0)
}