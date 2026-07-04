# 🔥 Fire & Smoke Detection System

<p align="center">
  <b>Real-time computer vision system for detecting fire and smoke using YOLO (Ultralytics)</b>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-blue?logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/YOLO-Ultralytics-00FFFF?logo=yolo&logoColor=black" />
  <img src="https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?logo=pytorch&logoColor=white" />
  <img src="https://img.shields.io/badge/OpenCV-Computer%20Vision-5C3EE8?logo=opencv&logoColor=white" />
  <img src="https://img.shields.io/badge/Status-Active-brightgreen" />
</p>

<p align="center">
  <a href="#-real-time-detection">Real-Time</a> •
  <a href="#-batch-processing">Batch</a> •
  <a href="#-web-interface-gradio">Web UI</a> •
  <a href="#-installation">Install</a> •
  <a href="#-quick-start">Quick Start</a>
</p>

---

## 📌 Overview

A **production-ready computer vision pipeline** for early detection of **fire** and **smoke** in images, videos, and live camera streams.

Built with **YOLO (Ultralytics)**, the system is optimized for low-latency inference — suitable for surveillance, industrial safety, and emergency alert scenarios.

### 🎯 Detectable Classes

| Class | Label | Description |
|-------|-------|-------------|
| 🔥 | `fire` | Open flames, fire sources |
| 🌫 | `smoke` | Smoke plumes, haze, smog |

---

## ✨ Features

- ⚡ **Real-time inference** — webcam, CCTV, RTSP streams
- 📦 **Batch processing** — images & videos with auto-saved annotations
- 🌐 **Gradio web UI** — drag & drop, instant results
- 🎯 **Bounding box detection** with confidence scores
- 🔧 **Configurable** — confidence threshold, model path, input source
- 💾 **Export results** — annotated frames/videos to output folder

---

## 🏗 Architecture

```mermaid
flowchart LR
    A[Input Source] --> B{Mode}
    B -->|Live| C[Webcam / RTSP]
    B -->|Batch| D[Images / Videos]
    B -->|Web| E[Gradio UI]
    C --> F[YOLO Inference]
    D --> F
    E --> F
    F --> G[Post-processing]
    G --> H[Annotated Output]
    G --> I[Alerts / Logs]
```
---

## ⚡ System Modes

### 🚀 Real-Time Detection
<p align="center">
  <img src="./real_time_screen.png" width="500px" />
</p>

- Webcam / CCTV / live stream support  
- Frame-by-frame inference  
- Low latency bounding box detection  

**Use cases:**
- Smart surveillance systems
- Industrial safety monitoring
- Emergency fire alert systems

---

### 📦 Batch Processing
<p align="center">
  <img src="./batch_service_screen.png" width="100%" />
</p>

- Image & video file inference  
- Saves annotated results automatically  
- Optimized for offline processing  

**Use cases:**
- Dataset evaluation
- Video forensic analysis
- Model benchmarking

---

### 🌐 Web Interface (Gradio)
- Simple drag & drop UI  
- Upload images or videos  
- Get annotated detection results instantly  

---

## 🧠 Model Architecture

- Model: **YOLO (Ultralytics)**
- Framework: PyTorch
- Training: Custom dataset (fire + smoke annotations)
- Weights: `runs/detect/train-2/weights/best.pt`

---
