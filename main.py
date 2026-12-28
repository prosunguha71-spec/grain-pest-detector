"""Start the detector.  python main.py [--image photo.jpg] [--model best.pt] [--every 60]"""
import argparse
import time
import cv2
import alerts
import config
import storage
from camera import Camera
from detector import Detector, draw


def main():
    ap = argparse.ArgumentParser(description="Stored grain pest detector")
    ap.add_argument("--image", help="check one photo and stop")
    ap.add_argument("--model", help="trained YOLO model file")
    ap.add_argument("--every", type=int, default=60, help="seconds between checks")
    args = ap.parse_args()

    detector = Detector(args.model)
    camera = None if args.image else Camera()
    previous = None
    while True:
        frame = cv2.imread(args.image) if args.image else camera.read()
        if frame is None:
            raise SystemExit("Cannot open that picture")
        boxes = detector.detect(frame)
        count = len(boxes)
        cv2.imwrite(config.PHOTO_FILE, draw(frame, boxes))
        storage.save(count)
        print("Insects:", count)
        if alerts.should_alert(count, previous):
            alerts.send(f"Pest warning: {count} insects detected. Check the grain.")
        previous = count
        if args.image:
            break
        time.sleep(args.every)


if __name__ == "__main__":
    main()
