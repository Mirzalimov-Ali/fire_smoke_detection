from pathlib import Path

# ==========================================
# PROJECT PATHS
# ==========================================
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

# ==========================================
# ROBOFLOW
# ==========================================
ROBOFLOW_API_KEY = "API_KEY"

WORKSPACE = "ember-9pwq0"
PROJECT = "fire-tzv16"
VERSION = 14
DATASET_FORMAT = "yolo26"

# ==========================================
# TRAINING
# ==========================================
MODEL_NAME = "yolo26s.pt"

IMAGE_SIZE = 640
BATCH_SIZE = 16
EPOCHS = 50

DEVICE = 0