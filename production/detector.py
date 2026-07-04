import time
import cv2
import numpy as np
import ctypes


def resize_with_padding(frame, screen_width, screen_height):

    h, w = frame.shape[:2]

    scale = min(screen_width / w, screen_height / h)

    new_w = int(w * scale)
    new_h = int(h * scale)

    resized = cv2.resize(frame, (new_w, new_h))

    canvas = np.zeros(
        (screen_height, screen_width, 3),
        dtype=np.uint8
    )

    x = (screen_width - new_w) // 2
    y = (screen_height - new_h) // 2

    canvas[y:y + new_h, x:x + new_w] = resized

    return canvas


def detect_video(model, source):

    cap = cv2.VideoCapture(source)

    user32 = ctypes.windll.user32

    SCREEN_WIDTH = user32.GetSystemMetrics(0)
    SCREEN_HEIGHT = user32.GetSystemMetrics(1)

    WINDOW_NAME = "🔥 Fire Detection System"

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)

    cv2.setWindowProperty(
        WINDOW_NAME,
        cv2.WND_PROP_FULLSCREEN,
        cv2.WINDOW_FULLSCREEN
    )

    while cap.isOpened():

        ret, frame = cap.read()

        if not ret:
            break

        start = time.perf_counter()

        results = model.predict(
            frame,
            verbose=False
        )

        inference = (time.perf_counter() - start) * 1000

        frame = results[0].plot()

        fps = 1000 / inference if inference > 0 else 0

        fire = 0
        smoke = 0

        for cls in results[0].boxes.cls.tolist():

            name = results[0].names[int(cls)]

            if name.lower() == "fire":
                fire += 1

            elif name.lower() == "smoke":
                smoke += 1

        cv2.rectangle(frame, (0, 0), (420, 120), (30, 30, 30), -1)

        cv2.putText(
            frame,
            f"FPS: {fps:.1f}",
            (15, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0,255,0),
            2
        )

        cv2.putText(
            frame,
            f"Inference: {inference:.1f} ms",
            (15,60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255,255,255),
            2
        )

        cv2.putText(
            frame,
            f"Fire: {fire}",
            (15,90),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0,0,255),
            2
        )

        cv2.putText(
            frame,
            f"Smoke: {smoke}",
            (150,90),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (150,150,150),
            2
        )

        if fire > 0:

            cv2.putText(
                frame,
                "!!! FIRE DETECTED !!!",
                (420,50),
                cv2.FONT_HERSHEY_DUPLEX,
                1.2,
                (0,0,255),
                3
            )

        frame = resize_with_padding(
            frame,
            SCREEN_WIDTH,
            SCREEN_HEIGHT
        )

        cv2.imshow(WINDOW_NAME, frame)

        if cv2.waitKey(1) & 0xFF == 27:
            break

    cap.release()

    cv2.destroyAllWindows()