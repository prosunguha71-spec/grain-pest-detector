"""Train the insect model (use Google Colab with GPU)."""
from ultralytics import YOLO

YOLO("yolov8n.pt").train(data="data.yaml", epochs=60, imgsz=960)
