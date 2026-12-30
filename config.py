"""All settings in one place."""
THRESHOLD = 5            # warn at this many insects
RISE = 3                 # or when the count rises by this much
MIN_AREA, MAX_AREA = 40, 1500   # blob size in pixels (basic mode)
DARKNESS = 80            # pixels darker than this may be insects (basic mode)
CONFIDENCE = 0.4         # trained model confidence
CSV_FILE = "counts.csv"
PHOTO_FILE = "latest.jpg"
PORT = 8000
ROBOFLOW_MODEL = "prosuns-workspace/rice-grain-pests-large-jy0ru-1-rfdetr-small-t1"
