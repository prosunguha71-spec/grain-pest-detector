"""Makes sample.jpg with 7 fake insects, to test without a camera."""
import cv2
import numpy as np

image = np.full((480, 640, 3), (150, 200, 220), np.uint8)
for i in range(7):
    cv2.ellipse(image, (60 + i * 80, 240), (12, 6), i * 25, 0, 360, (20, 30, 40), -1)
cv2.imwrite("sample.jpg", image)
print("Created sample.jpg")
