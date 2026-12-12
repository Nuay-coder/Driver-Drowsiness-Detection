# Driver Drowsiness Detection

Real-time drowsiness detection from a webcam. Haar cascades find the face and eyes, an **EfficientNetV2-B3** classifier (TensorFlow/Keras) labels each eye `open` or `close`, and when both eyes stay closed the app flashes a warning and sounds an alarm.

https://github.com/user-attachments/assets/a78964a7-5149-4242-9f85-6cbc9572b958

*Face blurred for privacy; the eye regions the model classifies are left sharp.*

## Highlights

- **98.6% accuracy, macro-F1 0.986** on 10 people the model never saw in training (17,451 images).
- **Split by person, not by image.** Whole subjects go to train, val or test, so the score measures how the model handles new faces.
- **Same preprocessing everywhere.** Training, evaluation and the live app share one `preprocess_eye()` function.
- **Stable alerts in real time.** A 5-frame majority vote per eye smooths out blinks, and the alarm plays on a background thread so the video loop never blocks.

## How it works

1. Each webcam frame is flipped and converted to grayscale. A Haar cascade then finds the face.
2. Inside the upper half of the face, a second cascade finds both eyes. If it can't find exactly two, fixed proportions of the face box are used instead.
3. Each eye crop is resized to 150×150 and classified as `open` / `close`.
4. Each eye's label is the majority vote of its last 5 predictions. While both eyes read closed, a counter goes up; otherwise it decays.
5. At 20 closed frames the screen flashes **DROWSY! WAKE UP!** and the alarm plays, with a 3-second cooldown between alarms.

Thresholds, window size, alarm sound and cooldown are constants at the top of `drowsiness_detection.py`.

## Results

`python evaluate.py`: 10 held-out people, none of them in train or val.

| Metric | Value |
|---|---|
| Accuracy | **98.60%** |
| Macro-F1 | **0.986** |
| Recall: open / close | 98.97% / 98.22% |
| Per-person accuracy | mean 98.2%, range 95.5–99.9% |
| Test images (open / close) | 17,451 (8,916 / 8,535) |

<img src="assets/confusion_matrix.png" width="380" alt="Confusion matrix on the 10 held-out people">

These are per-image scores on the [MRL Eye Dataset](https://www.kaggle.com/datasets/tauilabdelilah/mrl-eye-dataset), which is made of infrared eye close-ups. They are not a measure of how reliable the alarm is on an ordinary webcam.

## Quickstart

Needs a webcam and Python 3.11.

```bash
git clone https://github.com/Nuay-coder/Driver-Drowsiness-Detection.git
cd Driver-Drowsiness-Detection
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python drowsiness_detection.py     # press Q to quit
```

- The trained model (`best.keras`) is in the repo, so no training is needed to run the app.
- Grant camera permission on first run. On macOS it goes to the app that launched Python, such as Terminal or VS Code.
- OpenCV must stay on 4.x; version 5 removed the Haar cascade API. `requirements.txt` pins this.
- Tested on macOS (Apple Silicon) with Python 3.11, TensorFlow 2.21 and OpenCV 4.14.

## Training

Download the [MRL Eye Dataset](https://www.kaggle.com/datasets/tauilabdelilah/mrl-eye-dataset) and unzip it to `data/{train,test}/{open eyes,close eyes}`. The archive's folders are split by image rather than by person, so `train.py` pools them and re-splits by subject:

| Split | People | Images |
|---|---|---|
| train | 19 | 54,468 |
| val | 8 | 12,979 |
| test | 10 | 17,451 |

```bash
python train.py      # writes runs/grouped/{best.keras, splits.json, history.csv}
python evaluate.py --model runs/grouped/best.keras --splits runs/grouped/splits.json
```

- **Model:** EfficientNetV2-B3 (ImageNet weights) with the last 30% of blocks 3–6 fine-tuned. Head: GAP → Dense(1024) → Dropout(0.2) → softmax.
- **Augmentation** (training only): flip, small rotation and shift, brightness, contrast.
- **Fit:** Adam, batch size 64. Early stopping and checkpointing both watch validation loss on unseen people.
- The split and training log behind `best.keras` are in `assets/`.

<details>
<summary>Train on Google Colab (GPU)</summary>

Put `data.zip`, `train.py`, `evaluate.py` and `drowsiness_detection.py` in a Drive folder, select a T4 GPU runtime, then run:

```python
from google.colab import drive
drive.mount('/content/drive')
D = '/content/drive/MyDrive/drowsiness'

!mkdir -p /content/work && cp {D}/*.py /content/work/
%cd /content/work
!unzip -q {D}/data.zip -d .
!python train.py --out {D}/runs/grouped
!python evaluate.py --model {D}/runs/grouped/best.keras --splits {D}/runs/grouped/splits.json
```

Copy the resulting `best.keras` into the project root to use it in the app.
</details>

## Project structure

| Path | Purpose |
|---|---|
| `drowsiness_detection.py` | Real-time app: detection, classification, overlay, alarm |
| `train.py` | Subject-disjoint split and training |
| `evaluate.py` | Scores a model on held-out people |
| `best.keras` | Trained model |
| `assets/` | Evaluation results, confusion matrix, split and training log |
| `haarcascade_*.xml` | Face and eye detectors |
| `alarm.wav` | Alarm sound (two-tone beep generated in code) |

## Limitations

- Haar cascades struggle with steep head tilt, glasses and dim light.
- Assumes a single driver in the frame.
- Educational project, not a safety device.

## Credits
- **Dataset:** [MRL Eye Dataset](https://mrl.cs.vsb.cz/eyedataset) (R. Fusek, ISVC 2018, [doi:10.1007/978-3-030-03801-4_38](https://doi.org/10.1007/978-3-030-03801-4_38)), via its [Kaggle mirror](https://www.kaggle.com/datasets/tauilabdelilah/mrl-eye-dataset).
- **Model:** [EfficientNetV2-B3](https://arxiv.org/abs/2104.00298) with ImageNet weights from [Keras Applications](https://keras.io/api/applications/).
- **Face and eye detectors:** Haar cascades from [OpenCV](https://github.com/opencv/opencv/tree/4.x/data/haarcascades) (Intel License, see file headers).

## License
Code: MIT, see [LICENSE](LICENSE). The dataset is not included or covered.
