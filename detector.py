"""Finds insects in a picture. Each result is a box (x, y, width, height)."""
import cv2
import config


class Detector:
    def __init__(self, model_path=None):
        self.model = None
        if model_path:
            from ultralytics import YOLO
            self.model = YOLO(model_path)

    def detect(self, frame):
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
