# Pakistani Number Plate Recognition (ANPR)

Gate access system: finds a number plate, reads it, checks it against a whitelist and logs it.

    image/video -> YOLOv8 finds plate -> crop -> reader -> format check -> whitelist -> CSV log

## Files

| File | What it does |
|---|---|
| `anpr.py` | All the main logic. **Read this first.** |
| `app.py` | Web app (photo, camera snapshot, video) |
| `live.py` | Live webcam or video file on a laptop |
| `evaluate.py` | Accuracy on the real test plates |
| `train.ipynb` | Trains both models on Google Colab |
| `whitelist.csv` | Registered vehicles |
| `samples/` | Drawn test plates (not real photos, do not use for accuracy) |
| `models/` | Put the trained `.pt` files here |
| `tests/` | Automatic checks of the logic |

## Try it before training
With no files in `models/`, the app uses EasyOCR on the whole photo. Upload **close-up** plate
photos (try `samples/`). After training, add `plate_detector.pt` to read full car photos.
You can deploy (Step 3) now and upload the models later.

## Step 1: Train (Google Colab)
Upload `train.ipynb` to https://colab.research.google.com, turn on the T4 GPU and run it.
Start early: training takes hours and free GPU time is limited. Part A alone gives a working
system (EasyOCR reads the plate). Part B adds the more specialised character reader.

## Step 2: Run on your laptop (Python 3.10 to 3.12)

    python -m venv venv
    venv\Scripts\activate          # Windows
    source venv/bin/activate       # Mac/Linux
    pip install -r requirements.txt

    streamlit run app.py           # web app
    python live.py                 # webcam, press q to quit
    python live.py --source car.mp4

The first EasyOCR run downloads its own model, so you need internet once.
`live.py` saves entries to `log.csv` (entries older than 30 days are deleted).

## Step 3: Deploy (Streamlit Community Cloud, free)
1. Create a GitHub repository and upload everything in this folder, **including `models/*.pt`**.
   The web upload limit is 25 MB per file; a YOLOv8n model is normally well under that.
2. Go to https://share.streamlit.io and sign in with GitHub.
3. **Create app**, pick the repository, main file `app.py`.
4. Under **Advanced settings** choose Python 3.12, then **Deploy**.
5. The first build takes several minutes. Open the link and test a photo.

If it fails, open the logs (**Manage app**) and copy the error text.
The app sleeps after about 12 hours without visitors, so open it before your demo.
The web log lasts only for your browser session: download the CSV to keep it.

## How it works (for your viva)
1. **Detection:** YOLOv8n draws a box around the plate.
2. **Reading:** if `char_reader.pt` exists, a second YOLOv8n detects each character; they are
   sorted top to bottom, left to right. Otherwise EasyOCR reads the crop, first as it is, then
   after grayscale, noise removal and Otsu thresholding.
3. **Format check:** regex `^[A-Z]{2,3}\d{3,4}$`, plus fixing mix-ups such as O/0 and I/1.
4. **Confirmation:** in video, a plate must be read twice before it is logged.
5. **Gate:** green = authorized, red = unauthorized.

## Changes from the proposal (mention in your report)
* P-LPCD labels **characters**, not whole plates, so the plate detector is trained on a second
  dataset ([Pakistan License Plate Detection](https://universe.roboflow.com/license-plate-yf8bv/pakistan-license-plate-detection), MIT licence).
  The synthetic-then-real training from the proposal is used for the character reader.
* Training uses 10,000 of the 40,000 synthetic images to save time.
* P-LPCD has 36 characters **plus** a PUNJAB class (37 in total).

## Results (fill in after training, do not guess)

| Measure | Target | Result |
|---|---|---|
| Plate detection mAP50 | - | |
| Exact plate match, EasyOCR | 80% | |
| Exact plate match, YOLO reader | 80% | |
| Speed in `live.py` (average FPS) | 10 | |

The FPS shown counts displayed frames; only every 5th frame is analysed (`--every`). Say so in the report.

**Failure cases:** open `failures.csv`, show 3 to 5 wrong plates and explain why
(blur, angle, dirt, 0/O confusion).

**Limitations:** Punjab plate formats only, daytime and roughly front-on views, one character
misread gives a wrong result, so it must not be used for fines.

## Demo video (2 to 3 minutes)
1. The problem and the pipeline (20 s).
2. Web app: a registered car (green), then an unknown car (red).
3. `live.py` with a video or webcam, then open `log.csv`.
4. Accuracy table and one failure case.

Use your own vehicles or cars whose owners agreed, or blur the plates.

## Tests
    pytest

## Credits
P-LPCD: Zenodo, DOI 10.5281/zenodo.17182320. Libraries: Ultralytics YOLOv8, EasyOCR, OpenCV, Streamlit.
