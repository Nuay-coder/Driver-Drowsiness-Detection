


# Driver Drowsiness Detection

Real-time driver drowsiness detection from a webcam. **Haar Cascades** locate the face and eyes, each eye crop is classified as `open` or `close` by an **EfficientNetV2-B3** model (transfer learning, Keras), and once the eyes stay closed past a threshold the app flashes a warning banner and plays an alarm sound.

## Demo
https://github.com/user-attachments/assets/a78964a7-5149-4242-9f85-6cbc9572b958

![Drowsiness detected — both eyes classified as closed for 24 consecutive frames, alarm firing](screenshot.jpg)

*The face is deliberately blurred for privacy; the eye regions the model actually classifies are left sharp.*

---

## Quickstart

```bash
# 1) clone and enter the project
git clone https://github.com/Nuay-coder/Driver-Drowsiness-Detection.git
cd Driver-Drowsiness-Detection

# 2) create a virtual environment
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# 3) install dependencies
pip install -r requirements.txt

# 4) run
python drowsiness_detection.py     # press Q to quit
```

### Runtime requirements

- **A real webcam must be attached.** The script opens the camera with `cv2.VideoCapture(0)` and renders through a `cv2.imshow()` window, so it cannot run on Google Colab, a headless Docker container, or an SSH session with no display (`ret` comes back `False` and the loop exits immediately).
- On the first run macOS and Windows ask for camera permission — it has to be granted or no frames are read. On macOS the permission is attached to whichever app launched Python (Terminal / iTerm / VS Code); check System Settings → Privacy & Security → Camera.
- **Python 3.11 is the version this project is verified on** (see *Verified environment* below). `requirements.txt` sets no TensorFlow upper bound, so pip resolves the newest release your interpreter supports; on a very new Python, TensorFlow may have no matching wheel yet — in that case use 3.11.
- **Apple Silicon (M1–M4):** plain `pip install tensorflow` works natively on arm64 — the separate `tensorflow-macos` package is no longer needed. Add `tensorflow-metal` for GPU acceleration, though a model this size runs fine on CPU.
- **Linux:** `opencv-python` needs a GUI backend. If `cv2.imshow()` errors out, install `sudo apt install libgl1 libglib2.0-0`.
- Install from `requirements.txt` rather than installing packages one by one — `opencv-python` must stay on the 4.x line (OpenCV 5 removed the Haar cascade API this project uses).

### Verified environment

Last run end-to-end on this setup (macOS, Apple Silicon / arm64):

| | Version |
|---|---|
| Python | 3.11.18 |
| TensorFlow | 2.21.0 (Keras 3.15.1) |
| OpenCV | 4.14.0 |
| NumPy | 2.4.6 |
| pygame | 2.6.1 |

`best.keras` (97.5 MiB) and `Fahh.mp3` are committed to the repo, so a fresh clone runs as-is — no retraining needed.

`data.zip` (329.6 MiB) exceeds GitHub's 100 MiB limit and is gitignored. It is only needed to retrain the model; download it from the [MRL Eye Dataset on Kaggle](https://www.kaggle.com/datasets/tauilabdelilah/mrl-eye-dataset) (see [Dataset](#dataset)).

---

## Repository layout

| File | Purpose |
|---|---|
| `drowsiness_detection.py` | Real-time detection app (inference + alarm + overlay) |
| `train.py` | Trains `best.keras` with a subject-disjoint train/val/test split (see [Training](#training)) |
| `evaluate.py` | Scores a model on the held-out test people of a split (`assets/splits.json` by default) |
| `assets/` | Results for `best.keras` (`eval_results.json`, `confusion_matrix.png`) plus the `splits.json` and `history.csv` from its training run |
| `best.keras` | Trained model loaded by the main script |
| `Fahh.mp3` | Alarm sound |
| `haarcascade_frontalface_default.xml`, `haarcascade_eye.xml` | Haar cascades, loaded directly by the script |
| `data.zip` | Eye-image training set (not in the repo — download from Kaggle) |
| `screenshot.jpg` | Screenshot of the running app, shown at the top of this README |
| `requirements.txt` | Dependencies |

---

## How it works

1. Read a frame from the camera → flip horizontally → convert to grayscale.
2. `haarcascade_frontalface_default` detects faces (`minSize=(120,120)`).
3. Within the upper half of each face, `haarcascade_eye` detects eyes — if exactly two are found their bounding boxes are used, otherwise the code falls back to geometric crops at fixed proportions of the face box.
4. Each eye crop is resized to 150×150, converted to RGB, and classified as `open` / `close`.
5. Per-eye temporal smoothing with `deque(maxlen=5)` (majority vote) suppresses false positives from blinking.
6. When both eyes read as closed, `closed_frames += 1`; otherwise it decays by 1 (floored at 0).
7. At `closed_frames >= 20` the driver is considered drowsy: a red banner blinks and `AlarmPlayer.trigger()` plays the sound on a background thread (3-second cooldown, so the video loop never blocks and alarms never overlap).

### Tunable parameters

Edit the Config block at the top of `drowsiness_detection.py`.

| Variable | Default | Meaning |
|---|---|---|
| `MODEL_PATH` | `best.keras` | Path to the model |
| `IMG_SIZE` | `(150, 150)` | Model input size (must match training) |
| `CLASSES` | `['open', 'close']` | Class order must match the training labels (`open eyes`=0, `close eyes`=1) |
| `CLOSED_THRESH` | `20` | Consecutive closed-eye frames before alerting (higher = less sensitive) |
| `SMOOTH_WINDOW` | `5` | Smoothing window size |
| `ALARM_SOUND` | `Fahh.mp3` | Alarm audio file |
| `ALARM_COOLDOWN` | `3.0` | Seconds to wait before the alarm can fire again |

Playback uses `pygame` when installed, otherwise it falls back to `winsound` (Windows), `afplay` (macOS), or `aplay` (Linux). Note that `aplay` and `winsound` only handle `.wav`, so on those two platforms an `.mp3` alarm needs `pygame` installed.

---

## Training

`best.keras` is trained by `train.py`. It pools both folders of the archive and assigns **whole people** (MRL encodes the subject in each filename, e.g. `s0002_00001_...`) to train, val or test, so the test score measures how the model does on people it has never seen:

```
[SPLIT] train 19 subjects,  54468 images (27530 open / 26938 close)
[SPLIT] val    8 subjects,  12979 images (6506 open / 6473 close)
[SPLIT] test  10 subjects,  17451 images (8916 open / 8535 close)
```

1. **Split:** a seeded search (`--seed 42`) that keeps test around 20% and val around 15% of the images, with balanced classes. `s0002` and `s0003`, who appear only in the archive's test folder, are always placed in test. The split used for the shipped model is saved in `assets/splits.json`.
2. **Preprocessing:** the app's own `preprocess_eye()` (BGR→RGB, 150×150, float32 0–255), so training, evaluation and the webcam loop see identical inputs.
3. **Augmentation (training only):** horizontal flip, small rotation and shift, brightness and contrast, for the lighting and head-pose weaknesses listed below. These layers do nothing at inference, so the app loads the model unchanged.
4. **Model:** `EfficientNetV2B3` (imagenet weights, `include_top=False`), all layers frozen, then the last 30% of each of `block3`–`block6` unfrozen. Head: `GlobalAveragePooling2D` → `Dense(1024, relu, l2=0.01)` → `Dropout(0.2)` → `Dense(2, softmax)`.
5. **Fit:** `Adam(1e-3)` + `categorical_crossentropy`, batch size 64, up to 15 epochs. `ModelCheckpoint` and `EarlyStopping(patience=4)` both watch val loss. The shipped run stopped after 10 epochs and kept epoch 6 (val accuracy 99.0%); the per-epoch log is in `assets/history.csv`.
6. **Evaluate:** `python evaluate.py` scores `best.keras` on the test people listed in `assets/splits.json`.

`python train.py --split-only` prints the split without training.

### Running it on Google Colab

Training needs a GPU: on a laptop CPU it takes about 1 s per batch, which is hours per epoch. Colab is only used for training — the webcam app still runs on your own machine.

Put these four files in one Google Drive folder (e.g. `MyDrive/drowsiness/`): `data.zip`, `train.py`, `evaluate.py`, `drowsiness_detection.py` (the scripts import its preprocessing; it does not open a camera when imported). Then, in a notebook with **Runtime → Change runtime type → T4 GPU**:

```python
from google.colab import drive
drive.mount('/content/drive')

D = '/content/drive/MyDrive/drowsiness'

# copy the code to local disk and unzip the data there (much faster than reading from Drive)
!mkdir -p /content/work && cp {D}/*.py /content/work/
%cd /content/work
!unzip -q {D}/data.zip -d .

# train: results are written straight to Drive, so nothing is lost if Colab disconnects
!python train.py --out {D}/runs/grouped

# score on the held-out people
!python evaluate.py --model {D}/runs/grouped/best.keras --splits {D}/runs/grouped/splits.json
```

Download `runs/grouped/` from Drive, copy its `best.keras` into the project root for the app, and its `splits.json`, `history.csv` and evaluation results into `assets/`.

### Dataset

Source: [MRL Eye Dataset](https://www.kaggle.com/datasets/tauilabdelilah/mrl-eye-dataset) (Kaggle) — download it and arrange it as `data/{train,test}/{open eyes,close eyes}` at the project root. (The local `data.zip` is this dataset as distributed.) The archive's `train` / `test` folders are divided by image rather than by person, and some people appear in both, so `train.py` pools the two folders and re-splits them by subject.

| Split | open eyes | close eyes |
|---|---|---|
| train | 41,295 | 40,380 |
| test | 1,657 | 1,566 |

### Results

`best.keras` on the 10 test people, none of whom appear in train or val (`python evaluate.py`):

| | |
|---|---|
| Test subjects | 10 (s0002, s0003, s0011, s0012, s0020, s0023, s0024, s0026, s0027, s0029) |
| Images (open / close) | 17,451 (8,916 / 8,535) |
| **Accuracy** | **98.60%** |
| **Macro-F1** | **0.986** |
| Recall: open / close | 98.97% / 98.22% |
| Per-person accuracy | mean 98.2%, lowest 95.5% (s0027), highest 99.9% (s0002) |

![Confusion matrix on the 10 held-out subjects](assets/confusion_matrix.png)

**How to read these numbers**

- **Test people were never used for training or for choosing the epoch.** That job went to 8 other people in val, so the score reflects new faces.
- **One person, s0012, contributes half the test images** (8,728), so the per-person mean (98.2%) is reported alongside the pooled accuracy.
- **Errors go both ways:** 92 open eyes were called closed, and 152 closed eyes were called open. These are per-image scores. The app only alerts after both eyes read closed for about 20 frames, with a 5-frame majority vote per eye, so single-frame errors are smoothed out. These numbers do not measure how reliable the alarm is while driving.
- **MRL images are infrared close-ups of the eye.** Crops from an ordinary webcam look different, so these figures describe the classifier on this dataset, not accuracy on your camera.
- `assets/eval_results.json` holds the full report, including per-person accuracy.

---

## Notes and known limitations

- **OpenCV 4.x only.** OpenCV 5 removed `CascadeClassifier` and stopped shipping the `haarcascade_*.xml` files, so `pip install opencv-python` without an upper bound pulls a release this project cannot run on. `requirements.txt` pins `opencv-python>=4.8,<5`, and the script fails with an explanatory message if it is run against 5.x. Porting to OpenCV 5 means replacing the cascades with `cv2.FaceDetectorYN` (DNN-based, more accurate, needs a separate ONNX model).
- Paths are resolved relative to the script's own location, so it can be run from any working directory.
- Eye crops are not normalized before inference (passed as float32 in the 0–255 range), which matches training because `EfficientNetV2` includes its own rescaling layer. Swapping the backbone means revisiting this.
- Haar cascades are sensitive to lighting and camera angle: steep head tilt, glasses, or dim light make eye detection fail and push the code onto the less accurate geometric fallback.
- Multiple faces in one frame are handled poorly — `left_hist` / `right_hist` are shared state across all faces. The design assumes a single driver.
- `model.predict()` is called once per eye per frame. If the frame rate is low, lower the camera resolution or batch both eyes into a single prediction.
- This is an educational/demo project, not a safety device to rely on while actually driving.
