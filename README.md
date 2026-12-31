# Stored Grain Pest Detector

A web app that counts insects in photos of stored rice and wheat and warns early, so the grain can be checked before the damage spreads.

**Live website:** https://grain-pest-detector.onrender.com

It is a student prototype. See Limitations before relying on it.

## What it is used for
Insects in stored grain are small and easy to miss. This project is meant for homes, small shops and storage rooms:

1. Spread a sample of grain in a thin layer and take a photo.
2. The system counts the insects and marks them with boxes.
3. It shows Safe, Watch or Danger and saves the reading.
4. If the count is high or rising, it can send a message or call the owner.

## Using the website
| Who | What they can do |
|---|---|
| Anyone with the link | View the dashboard, latest photo, graphs and history |
| Owner (password) | Upload and scan photos, change settings, send alerts |

The free host sleeps when unused, so the first visit can take about a minute. History and the latest photo are lost when it restarts.

| Menu | What is there |
|---|---|
| Home | Latest count and status |
| Scan | Photo upload (click or drag) and live camera |
| History | Bar graph, line graph, readings, search and filter |
| Reports | PDF report and history download |
| Settings | Warning level, storage guide, alerts and calling |

## Features
- Insect counting with a trained model, and a basic dark-spot mode without one
- Camera choice for laptop or phone webcams (one captured picture per check)
- Status: Safe (0 insects), Watch (below the warning level), Danger (at or above it)
- Warning level you can change (starts at 5)
- Temperature and humidity guide (a simple rule, not a measurement)
- Telegram message and Telegram voice call alerts
- Button that opens your calling app for a number you type
- Opening animation, dark and light mode, moving background and button sounds

An automatic alert is sent when the count first reaches the warning level, or rises by 3 or more.

## How it works
    Photo or camera -> Python server -> model (Roboflow) or dark-spot detection
                    -> boxes and count -> saved history -> dashboard and alerts

## What I used
| Tool | Used for |
|---|---|
| Python | All server code |
| OpenCV and NumPy | Reading photos, basic detection, drawing boxes |
| Python http.server | The web server, without a web framework |
| HTML, CSS, JavaScript, SVG | Dashboard, graphs and animations |
| Roboflow | Hosting the trained insect detection model |
| Telegram Bot API | Text alerts |
| CallMeBot | Telegram voice calls (third-party service) |
| Git and GitHub | Saving and sharing the code |
| Render | Hosting the website |

## Run it on your computer (Windows PowerShell, Python 3)
    git clone https://github.com/prosunguha71-spec/grain-pest-detector.git
    cd grain-pest-detector
    pip install -r requirements.txt
    python dashboard.py

Open http://localhost:8000. Press Ctrl+C to stop. Test the code with `python test_project.py`.

## Settings
Set these as environment variables. Never put keys or passwords in the code.

| Name | Used for |
|---|---|
| ROBOFLOW_API_KEY | Trained model (without it, basic mode) |
| TG_TOKEN and TG_CHAT_ID | Telegram messages |
| CALL_USER | Voice call to your Telegram @username |
| APP_PASSWORD | Protects changes on the website (required on Render) |
| TZ | Time zone online, for example Asia/Kolkata |

The trained model needs internet and access to the author's Roboflow project. To use your own, change ROBOFLOW_MODEL in config.py.

## Deploy on Render
- Build command: `pip install opencv-python-headless numpy`
- Start command: `python dashboard.py`
- Add the settings above under Environment.

## Files
| File | Job |
|---|---|
| dashboard.py | Website and server |
| detector.py | Counts insects |
| alerts.py | Messages and calls |
| storage.py | Saves history |
| config.py | Settings |
| main.py | Command-line detector |
| camera.py | Camera for the command-line detector |
| train.py | Example script to train your own YOLO model |
| make_sample.py | Makes a test picture |
| test_project.py | Automatic tests |

## Limitations
- It can give false counts on unfamiliar pictures, and basic mode counts any small dark object.
- Accuracy has not been checked against manual counts on real stored grain.
- Uploaded photos on the website are visible to anyone with the link.
- The hardware (Raspberry Pi, camera and box) is not built yet.

## Future work
- Build the camera box with a Raspberry Pi
- Compare the model's counts with manual counts
- Add permanent online storage

## Earlier screenshots
![Dashboard screenshot](screenshot.png)
![Dashboard screenshot](screenshot2.png)

Taken with simulated images, before the new design.

## Trained model result
![Model result](model-result.jpg)

Tested on a dataset image. Photo from [rice grain pests large](https://universe.roboflow.com/rice-grain-pest-dataset/rice-grain-pests-large) by Rice Grain Pest Dataset, CC BY 4.0, with detection boxes added.
