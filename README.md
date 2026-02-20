# 👜 Bag Counter using YOLOv8

An AI-powered Bag Detection and Counting System built using **YOLOv8** and **OpenCV**.  
This project detects bags in images/videos and counts them in real-time.

---

## 🚀 Features

- 🔍 Object Detection using YOLOv8
- 🎯 Custom-trained model for Bag detection
- 📦 Real-time bag counting
- 📹 Works on images and videos
- 📊 Train your own dataset
- 🧠 Deep Learning based solution

---

## 🛠 Tech Stack

- Python 3.12
- YOLOv8 (Ultralytics)
- OpenCV
- PyTorch
- NumPy

---

## 📂 Project Structure
BagCounter/
│
├── dataset/
│ ├── train/
│ │ ├── images/
│ │ └── labels/
│ ├── valid/
│ │ ├── images/
│ │ └── labels/
│ ├── test/
│ │ ├── images/
│ │ └── labels/
│ └── data.yaml
│
├── runs/
├── bag_counter.py
├── yolov8n.pt
└── README.md


---

## 🧠 Model Training

Train the YOLO model using:

```bash
yolo detect train model=yolov8n.pt data=dataset/data.yaml epochs=50 imgsz=640
