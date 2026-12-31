# Stored Grain Pest Detector

A camera watches a small sample box or trap placed in stored rice or wheat. The software counts insects, keeps a history and sends an early warning.

## Features
- Counts insects in an uploaded photo or a camera view, using a trained model
- Safe, Watch or Danger status, with a warning level you can change
- Bar graph, line graph, recent readings, history download and PDF report
- Telegram message and Telegram voice call alerts
- Temperature and humidity guide (a simple rule, not a measurement)
- Opening animation, menu bar and motion effects

## Run it (Windows PowerShell, Python 3)
    pip install -r requirements.txt
    python dashboard.py

Open http://localhost:8000. Press Ctrl+C to stop.

Optional settings. Enter them in the terminal before starting, and never put keys in the code:

| Setting | Used for |
|---|---|
| ROBOFLOW_API_KEY | Trained model (without it, basic dark-spot mode) |
| TG_TOKEN and TG_CHAT_ID | Telegram messages |
| CALL_USER | Telegram voice call to your @username, through CallMeBot |

Example: `$env:CALL_USER = "@your_username"`

The trained model needs internet and access to the author's Roboflow project. To use your own model, change ROBOFLOW_MODEL in config.py.

Test the code with `python test_project.py`.

## Files
| File | Job |
|---|---|
| main.py | Starts the detector |
| config.py | Settings |
| camera.py | Takes pictures |
| detector.py | Counts insects |
| storage.py | Saves history |
| alerts.py | Messages and calls |
| dashboard.py | Web dashboard |
| train.py | Trains a model |
| make_sample.py | Makes a test picture |
| test_project.py | Automatic tests |

## Limitations
- It can give false counts on unfamiliar pictures, and basic mode counts any small dark object.
- Accuracy has not been checked against manual counts on real stored grain.
- The hardware (Raspberry Pi, camera and box) is not built yet.

## Earlier screenshots
![Dashboard screenshot](screenshot.png)
![Dashboard screenshot](screenshot2.png)

Taken with simulated images, before the new design.

## Trained model result
![Model result](model-result.jpg)

Tested on a dataset image. Photo from [rice grain pests large](https://universe.roboflow.com/rice-grain-pest-dataset/rice-grain-pests-large) by Rice Grain Pest Dataset, CC BY 4.0, with detection boxes added.
