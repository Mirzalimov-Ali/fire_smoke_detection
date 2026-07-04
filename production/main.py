import os

os.chdir(r"C:\CV_projects\Object_Detection")

from ultralytics import YOLO
from detector import detect_video

model = YOLO("runs/detect/train-2/weights/best.pt")

detect_video(
    model,
    r"C:\CV_projects\Object_Detection\lighter.mp4"
)