"""Evaluate a model on the held-out test subjects of a train.py split.

train.py assigns whole people to train / val / test and records that in
splits.json. This script scores the model on every image of the test people
(from both folders of the archive), which were never used for training or for
choosing the epoch.

Usage:
    python evaluate.py                                  # best.keras + assets/splits.json
    python evaluate.py --model runs/grouped/best.keras --splits runs/grouped/splits.json
"""
import argparse
import json
import os
import re
from collections import Counter

import cv2
import numpy as np

# Reuse the live app's constants and preprocessing so offline scores measure
# exactly what the webcam loop feeds the model.
from drowsiness_detection import CLASSES, HERE, MODEL_PATH, preprocess_eye

# Dataset folder -> class name in CLASSES (['open', 'close']).
FOLDER_TO_CLASS = {"open eyes": "open", "close eyes": "close"}
SUBJECT_RE = re.compile(r"^(s\d+)_")
IMG_EXTS = (".png", ".jpg", ".jpeg")


def subject_of(filename):
    m = SUBJECT_RE.match(filename)
    if not m:
        raise ValueError(f"Cannot read subject ID from filename: {filename}")
    return m.group(1)


def list_split(split_dir):
    """Return [(path, label_idx, subject)] for one folder of the archive."""
    items = []
    for folder, cls in FOLDER_TO_CLASS.items():
        folder_path = os.path.join(split_dir, folder)
        if not os.path.isdir(folder_path):
            raise SystemExit(f"[ERROR] Missing folder: {folder_path}")
        label = CLASSES.index(cls)
        for name in sorted(os.listdir(folder_path)):
            if name.lower().endswith(IMG_EXTS):
                items.append((os.path.join(folder_path, name), label, subject_of(name)))
    return items


def list_all(data_dir):
    """Every image in the archive (its train/ and test/ folders pooled)."""
    return (list_split(os.path.join(data_dir, "train"))
            + list_split(os.path.join(data_dir, "test")))


def predict_all(model, items, batch_size):
    preds = []
    for start in range(0, len(items), batch_size):
        batch = []
        for path, _, _ in items[start:start + batch_size]:
            img = cv2.imread(path)  # BGR, same as a webcam frame
            if img is None:
                raise SystemExit(f"[ERROR] Cannot read image: {path}")
            batch.append(preprocess_eye(img))
        probs = model.predict(np.stack(batch), verbose=0)
        preds.extend(np.argmax(probs, axis=1).tolist())
        print(f"\r[INFO] Predicted {min(start + batch_size, len(items))}/{len(items)}",
              end="", flush=True)
    print()
    return np.array(preds)


def summarize(y_true, y_pred, subjects):
    from sklearn.metrics import classification_report, confusion_matrix

    labels = list(range(len(CLASSES)))
    report = classification_report(
        y_true, y_pred, labels=labels, target_names=CLASSES,
        digits=4, output_dict=True, zero_division=0,
    )
    per_subject = {}
    for s in sorted(set(subjects)):
        keep = subjects == s
        per_subject[s] = {
            "n_images": int(keep.sum()),
            "accuracy": float(np.mean(y_true[keep] == y_pred[keep])),
        }
    return {
        "subjects": sorted(set(subjects)),
        "n_images": int(len(y_true)),
        "per_class": dict(Counter(CLASSES[i] for i in y_true)),
        "accuracy": float(np.mean(y_true == y_pred)),
        "report": report,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "per_subject": per_subject,
    }


def print_summary(s):
    r = s["report"]
    print(f"\n=== test — {len(s['subjects'])} subjects, {s['n_images']} images ===")
    print(f"  {'':<8}{'precision':>10}{'recall':>10}{'f1':>10}{'support':>10}")
    for cls in CLASSES:
        c = r[cls]
        print(f"  {cls:<8}{c['precision']:>10.4f}{c['recall']:>10.4f}"
              f"{c['f1-score']:>10.4f}{int(c['support']):>10}")
    print(f"  accuracy {s['accuracy']:.4f}   macro-F1 {r['macro avg']['f1-score']:.4f}")
    print(f"  confusion matrix (rows = true {CLASSES}, cols = predicted):")
    for row in s["confusion_matrix"]:
        print("   ", row)
    accs = [v["accuracy"] for v in s["per_subject"].values()]
    print(f"\n=== per subject (mean {np.mean(accs):.4f}, min {np.min(accs):.4f}) ===")
    for subj, v in s["per_subject"].items():
        print(f"  {subj} n={v['n_images']:<5} accuracy {v['accuracy']:.4f}")


def save_confusion_png(summary, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay

    cm = np.array(summary["confusion_matrix"])
    disp = ConfusionMatrixDisplay(cm, display_labels=CLASSES)
    fig, ax = plt.subplots(figsize=(4.5, 4))
    disp.plot(ax=ax, cmap="Blues", colorbar=False, values_format="d")
    ax.set_title(f"Held-out test subjects ({len(summary['subjects'])} people)\n"
                 f"accuracy {summary['accuracy']:.2%}, n={summary['n_images']}",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", default=os.path.join(HERE, "data"),
                    help="folder containing the archive's train/ and test/")
    ap.add_argument("--model", default=MODEL_PATH)
    ap.add_argument("--splits", default=os.path.join(HERE, "assets", "splits.json"),
                    help="splits.json written by train.py")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--out", default=None,
                    help="where to write eval_results.json and the confusion matrix "
                         "(default: the folder holding --splits)")
    args = ap.parse_args()
    out = args.out or os.path.dirname(os.path.abspath(args.splits))

    with open(args.splits) as f:
        parts = json.load(f)["subjects"]
    seen = set(parts["train"]) | set(parts["val"])
    test = set(parts["test"])
    if seen & test:
        raise SystemExit(f"[ERROR] Subjects in both train/val and test: {sorted(seen & test)}")

    items = [it for it in list_all(args.data) if it[2] in test]
    print(f"[INFO] {len(test)} test subjects, {len(items)} images: {', '.join(sorted(test))}")

    import tensorflow as tf
    model = tf.keras.models.load_model(args.model)
    y_pred = predict_all(model, items, args.batch_size)
    y_true = np.array([label for _, label, _ in items])
    subjects = np.array([s for _, _, s in items])

    summary = summarize(y_true, y_pred, subjects)
    print_summary(summary)

    os.makedirs(out, exist_ok=True)
    json_path = os.path.join(out, "eval_results.json")
    with open(json_path, "w") as f:
        json.dump({"model": os.path.basename(args.model), "test": summary}, f, indent=2)
    png_path = os.path.join(out, "confusion_matrix.png")
    save_confusion_png(summary, png_path)
    print(f"\n[INFO] Wrote {json_path}")
    print(f"[INFO] Wrote {png_path}")


if __name__ == "__main__":
    main()
