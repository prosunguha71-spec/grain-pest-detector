"""Gets pictures from a Pi Camera or a laptop webcam."""
import cv2


class Camera:
    def __init__(self):
        try:
            from picamera2 import Picamera2
        except ImportError:
            self.pi, self.cam = False, cv2.VideoCapture(0)
        else:
            self.pi, self.cam = True, Picamera2()
            self.cam.configure(self.cam.create_still_configuration(
                main={"format": "RGB888", "size": (1280, 960)}))
            self.cam.start()

    def read(self):
        if self.pi:
            return self.cam.capture_array()
        ok, frame = self.cam.read()
        if not ok:
            raise SystemExit("Camera not found. Try: python main.py --image sample.jpg")
        return frame
