from src.config import (
    IMAGE_SIZE,
    BATCH_SIZE,
    EPOCHS,
    DEVICE,
)

def train_model(model, data_yaml):
    model.train(
        data=data_yaml,
        imgsz=IMAGE_SIZE,
        batch=BATCH_SIZE,
        epochs=EPOCHS,
        device=DEVICE
    )