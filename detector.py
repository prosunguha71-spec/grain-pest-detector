import base64
import json
import os
import urllib.error
import urllib.parse
import urllib.request

import cv2
import config


def ask_roboflow(frame, key):
    """Sends a picture to your Roboflow model and returns boxes as (x, y, width, height)."""
    scale = min(1.0, 1280 / max(frame.shape[:2]))
    small = cv2.resize(frame, None, fx=scale, fy=scale) if scale < 1 else frame
    data = base64.b64encode(cv2.imencode(".jpg", small)[1].tobytes())
    url = (f"https://serverless.roboflow.com/{config.ROBOFLOW_MODEL}?"
           + urllib.parse.urlencode({"api_key": key, "confidence": config.CONFIDENCE}))
    request = urllib.request.Request(
        url, data, {"Content-Type": "application/x-www-form-urlencoded"})
    try:
        with urllib.request.urlopen(request, timeout=60) as reply:
            found = json.load(reply)["predictions"]
    except urllib.error.HTTPError as error:
        raise RuntimeError(f"Roboflow error {error.code}. Check your API key and model name.")
    except OSError:
        raise RuntimeError("Cannot reach Roboflow. Check your internet connection.")
    return [(int((p["x"] - p["width"] / 2) / scale), int((p["y"] - p["height"] / 2) / scale),
             int(p["width"] / scale), int(p["height"] / scale))
            for p in found if p["confidence"] >= config.CONFIDENCE]


class Detector:
    def __init__(self, model_path=None):
        self.model = None
        self.key = None
        if model_path == "roboflow":
            self.key = os.getenv("ROBOFLOW_API_KEY")
            if not self.key:
                raise SystemExit("Set ROBOFLOW_API_KEY first.")
        elif model_path:
            from ultralytics import YOLO
            self.model = YOLO(model_path)

    def detect(self, frame):
        if self.key:
            return ask_roboflow(frame, self.key)
        if self.model:
            found = self.model(frame, conf=config.CONFIDENCE, verbose=False)[0].boxes.xyxy.tolist()
            return [(int(a), int(b), int(c - a), int(d - b)) for a, b, c, d in found]
        gray = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (5, 5), 0)
        _, mask = cv2.threshold(gray, config.DARKNESS, 255, cv2.THRESH_BINARY_INV)
        shapes, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        return [cv2.boundingRect(s) for s in shapes
                if config.MIN_AREA <= cv2.contourArea(s) <= config.MAX_AREA]


def draw(frame, boxes):
    for x, y, w, h in boxes:
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 0, 255), 2)
    cv2.putText(frame, f"Insects: {len(boxes)}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    return frame
