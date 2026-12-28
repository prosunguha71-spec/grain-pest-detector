"""Saves and loads the count history."""
import csv
import os
from datetime import datetime
import config


def save(count):
    new = not os.path.exists(config.CSV_FILE)
    with open(config.CSV_FILE, "a", newline="") as f:
        writer = csv.writer(f)
        if new:
            writer.writerow(["time", "count"])
        writer.writerow([datetime.now().isoformat(timespec="seconds"), count])


def history(limit=30):
    if not os.path.exists(config.CSV_FILE):
        return []
    with open(config.CSV_FILE, newline="") as f:
        return list(csv.DictReader(f))[-limit:]
