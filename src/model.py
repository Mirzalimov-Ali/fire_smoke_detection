from ultralytics import YOLO
from src.config import MODEL_NAME

def create_model():
    model = YOLO(MODEL_NAME)

    return model