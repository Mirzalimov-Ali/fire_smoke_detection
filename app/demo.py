import gradio as gr
from ultralytics import YOLO
import numpy as np
from PIL import Image
import time

# =========================
# LOAD MODEL
# =========================
model = YOLO("runs/detect/train-2/weights/best.pt")

# =========================
# PREDICT
# =========================
def predict(image):

    if image is None:
        return None, "No image provided"

    start = time.perf_counter()

    # YOLO expects numpy array or path
    results = model.predict(source=image, save=False)

    result = results[0]

    # annotated image with boxes
    annotated = result.plot()

    inference = (time.perf_counter() - start) * 1000

    return annotated, f"Inference: {inference:.2f} ms"

# =========================
# UI
# =========================
with gr.Blocks(
    title="Fire Detection",
    theme=gr.themes.Soft(primary_hue="red")
) as demo:

    gr.Markdown("# 🔥 Fire & Smoke Detection AI")

    with gr.Row():
        with gr.Column(scale=1):
            input_img = gr.Image(
                type="numpy",
                label="Upload Image",
                interactive=True,
                height=350
            )

            btn = gr.Button("Detect", variant="primary")

        with gr.Column(scale=1):
            output_img = gr.Image(
                label="Detection Result",
                interactive=False, 
                height=350
            )

            info = gr.Textbox(
                label="Inference Time",
                interactive=False
            )
            
    btn.click(
        fn=predict,
        inputs=input_img,
        outputs=[output_img, info]
    )

# =========================
# RUN
# =========================
if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860)