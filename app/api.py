from fastapi import FastAPI, File, UploadFile
from ultralytics import YOLO
from PIL import Image
import numpy as np
import time
import io

app = FastAPI()
model = YOLO("runs/detect/train-2/weights/best.pt")


@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    start = time.perf_counter()

    image_bytes = await file.read()
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

    results = model.predict(source=np.array(image), save=False)

    result = results[0]
    annotated = result.plot()  # numpy image (BGR)

    inference = (time.perf_counter() - start) * 1000

    return {
        "image": annotated.tolist(),
        "inference": inference
    }