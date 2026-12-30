# Stored Grain Pest Detector

A camera watches a small sample box or trap placed in stored rice or wheat. The software counts insects, keeps a history and sends an early warning.

## How it is used
1. Put the box or trap in the grain store.
2. The camera takes a photo every few minutes.
3. The software counts insects and saves the result.
4. If the count is high or rising, you get an alert and check the grain.

## Run on a laptop (Python 3 needed)
Open a terminal in this folder:

    pip install -r requirements.txt
    python make_sample.py
    python main.py --image sample.jpg
    python dashboard.py

Open http://localhost:8000. Press Ctrl+C to stop.
For live webcam checks, run `python main.py --every 10` in a second terminal.
Test the code with `python test_project.py`.

## Files
| File | Job |
|---|---|
| main.py | Starts the detector |
| config.py | Settings |
| camera.py | Takes pictures |
| detector.py | Counts insects |
| storage.py | Saves history |
| alerts.py | Sends warnings |
| dashboard.py | Web page |
| train.py | Trains the AI model |
| make_sample.py | Test picture |
| test_project.py | Automatic tests |

## Phone alerts (optional)
Set TG_TOKEN and TG_CHAT_ID from a Telegram bot.

## Limitations
Without a trained model, any small dark object is counted. For real use, label insect photos, run train.py, then use `python main.py --model best.pt`.

## Screenshot
![Dashboard](screenshot.png)

Upload a photo on the dashboard to check it. Tested on simulated images only.

## Screenshots
![Detection](screenshot.png)
![History](screenshot2.png)

Tested on simulated images only.

## Trained model result
![Model result](model-result.jpg)

Tested on a dataset image. Photo from [rice grain pests large](https://universe.roboflow.com/rice-grain-pest-dataset/rice-grain-pests-large) by Rice Grain Pest Dataset, CC BY 4.0, with detection boxes added.
