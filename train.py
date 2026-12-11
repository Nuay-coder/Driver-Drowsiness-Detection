"""Retrain the eye-state classifier with a subject-disjoint train/val/test split.

The Kaggle MRL archive is split by image, not by person, so the same people
appear on both sides. This script pools data/train and data/test, then assigns
whole subjects (s0001, s0002, ...) to exactly one of train / val / test:

  train  fits the weights
  val    picks the best epoch (ModelCheckpoint / EarlyStopping)
  test   never touched during training; scored at the end by evaluate.py

Model: EfficientNetV2-B3 (last 30% of blocks 3-6 unfrozen) with a Dense(1024)
head, plus light augmentation for lighting and head pose.
Preprocessing reuses the app's own preprocess_eye(), so training, evaluation
and the live webcam loop all see identical inputs.

Usage (GPU recommended, e.g. Google Colab):
    python train.py --data data --out runs/grouped
    python evaluate.py --model runs/grouped/best.keras --splits runs/grouped/splits.json
"""
import argparse
import json
import os
import random
import time

import cv2
import numpy as np

from drowsiness_detection import CLASSES, HERE, IMG_SIZE, preprocess_eye
from evaluate import list_all

# s0002 and s0003 appear only in the archive's test folder; pinning them to
# test keeps the split stable and guarantees two people with no images
# anywhere else.
DEFAULT_FORCE_TEST = ["s0002", "s0003"]


# =========================
# Subject-disjoint split
# =========================
def per_subject_counts(items):
    counts = {}
    for _, label, subj in items:
        counts.setdefault(subj, [0] * len(CLASSES))[label] += 1
    return counts


def choose_split(counts, test_frac, val_frac, force_test, seed, trials=5000):
    """Pick whole subjects for test and val so each holds roughly the target
    share of images with a class balance close to the full dataset's.

    Random search over subject orderings, deterministic for a given seed.
    """
    rng = random.Random(seed)
    total = sum(sum(c) for c in counts.values())
    overall_close = sum(c[1] for c in counts.values()) / total
    missing = [s for s in force_test if s not in counts]
    if missing:
        raise SystemExit(f"[ERROR] --force-test subjects not in data: {missing}")

    def stats(subjects):
        n = sum(sum(counts[s]) for s in subjects)
        close = sum(counts[s][1] for s in subjects)
        return n, (close / n if n else 0.0)

    def fill(start, pool, target):
        chosen, n = list(start), stats(start)[0]
        for s in pool:
            if n >= target:
                break
            chosen.append(s)
            n += sum(counts[s])
        return chosen

    free = sorted(set(counts) - set(force_test))
    best, best_score = None, float("inf")
    for _ in range(trials):
        rng.shuffle(free)
        test = fill(force_test, free, test_frac * total)
        rest = [s for s in free if s not in test]
        val = fill([], rest, val_frac * total)
        train = [s for s in rest if s not in val]

        score = 0.0
        for subset, frac in ((test, test_frac), (val, val_frac)):
            n, close = stats(subset)
            score += abs(n / total - frac) / frac        # size off target
            score += 2 * abs(close - overall_close)        # class balance off
        if score < best_score:
            best_score = score
            best = {"train": sorted(train), "val": sorted(val), "test": sorted(test)}
    return best


# =========================
# Data pipeline
# =========================
def make_dataset(items, batch_size, shuffle, seed):
    import tensorflow as tf

    paths = [p for p, _, _ in items]
    labels = np.array([l for _, l, _ in items], dtype=np.int32)

    def load(path):
        img = cv2.imread(path.decode() if isinstance(path, bytes) else str(path))
        if img is None:
            raise ValueError(f"Cannot read image: {path}")
        return preprocess_eye(img)  # BGR -> RGB float32 0-255, same as the app

    def tf_load(path, label):
        img = tf.numpy_function(load, [path], tf.float32)
        img.set_shape(IMG_SIZE + (3,))
        return img, tf.one_hot(label, len(CLASSES))

    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if shuffle:
        ds = ds.shuffle(len(paths), seed=seed, reshuffle_each_iteration=True)
    ds = ds.map(tf_load, num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)


# =========================
# Model (EfficientNetV2-B3 + augmentation)
# =========================
def build_model(weights, lr):
    import tensorflow as tf
    from tensorflow.keras import layers, regularizers

    base = tf.keras.applications.EfficientNetV2B3(
        include_top=False, weights=weights, input_shape=IMG_SIZE + (3,)
    )
    for layer in base.layers:
        layer.trainable = False
    for block in range(3, 7):
        block_layers = [l for l in base.layers if f"block{block}" in l.name]
        for layer in block_layers[-max(1, int(len(block_layers) * 0.3)):]:
            layer.trainable = True

    # Active only during fit(); identity at inference, so the live app needs
    # no change. Targets the README's known weak spots: lighting and head tilt.
    augment = tf.keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.05),
        layers.RandomTranslation(0.05, 0.05),
        layers.RandomBrightness(0.2, value_range=(0, 255)),
        layers.RandomContrast(0.2),
    ], name="augment")

    inputs = layers.Input(shape=IMG_SIZE + (3,))
    x = augment(inputs)
    x = base(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(1024, activation="relu",
                     kernel_regularizer=regularizers.l2(0.01))(x)
    x = layers.Dropout(0.2)(x)
    outputs = layers.Dense(len(CLASSES), activation="softmax")(x)

    model = tf.keras.Model(inputs, outputs)
    model.compile(optimizer=tf.keras.optimizers.Adam(lr),
                  loss="categorical_crossentropy", metrics=["accuracy"])
    return model


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", default=os.path.join(HERE, "data"),
                    help="folder containing train/ and test/ (both are pooled)")
    ap.add_argument("--out", default=os.path.join(HERE, "runs", "grouped"))
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--test-frac", type=float, default=0.20)
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--force-test", nargs="*", default=DEFAULT_FORCE_TEST,
                    help="subjects always placed in test")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--weights", default="imagenet",
                    help="'imagenet' or 'none' (no download; smoke tests only)")
    ap.add_argument("--limit", type=int, default=0,
                    help="use at most N images per split (smoke tests only)")
    ap.add_argument("--split-only", action="store_true",
                    help="print and save the split, then exit without training")
    args = ap.parse_args()

    items = list_all(args.data)
    counts = per_subject_counts(items)
    split = choose_split(counts, args.test_frac, args.val_frac,
                         args.force_test, args.seed)

    os.makedirs(args.out, exist_ok=True)
    by_part = {}
    summary = {"seed": args.seed, "subjects": split, "images": {}}
    for part, subjects in split.items():
        keep = set(subjects)
        part_items = [it for it in items if it[2] in keep]
        if args.limit:
            random.Random(args.seed).shuffle(part_items)
            part_items = part_items[:args.limit]
        by_part[part] = part_items
        n_close = sum(1 for _, l, _ in part_items if l == CLASSES.index("close"))
        summary["images"][part] = {"open": len(part_items) - n_close, "close": n_close}
        print(f"[SPLIT] {part:<5} {len(subjects):>2} subjects, {len(part_items):>6} images "
              f"({len(part_items) - n_close} open / {n_close} close): {', '.join(subjects)}")

    assert not (set(split["train"]) & set(split["val"]) | set(split["train"]) & set(split["test"])
                | set(split["val"]) & set(split["test"])), "subject leak between splits"

    with open(os.path.join(args.out, "splits.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[INFO] Wrote {os.path.join(args.out, 'splits.json')}")
    if args.split_only:
        return

    import tensorflow as tf
    tf.keras.utils.set_random_seed(args.seed)
    print(f"[INFO] GPUs: {tf.config.list_physical_devices('GPU') or 'none (CPU training is slow)'}")

    train_ds = make_dataset(by_part["train"], args.batch_size, True, args.seed)
    val_ds = make_dataset(by_part["val"], args.batch_size, False, args.seed)

    weights = None if args.weights.lower() == "none" else args.weights
    model = build_model(weights, args.lr)

    ckpt_path = os.path.join(args.out, "best.keras")
    callbacks = [
        # val is subject-disjoint now, so its loss is a fair stopping signal.
        tf.keras.callbacks.ModelCheckpoint(ckpt_path, monitor="val_loss",
                                           save_best_only=True, verbose=1),
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=args.patience,
                                         restore_best_weights=True),
        tf.keras.callbacks.CSVLogger(os.path.join(args.out, "history.csv")),
    ]
    start = time.time()
    model.fit(train_ds, validation_data=val_ds, epochs=args.epochs,
              callbacks=callbacks, verbose=1)
    print(f"[INFO] Training took {(time.time() - start) / 60:.1f} min")
    print(f"[INFO] Best model: {ckpt_path}")
    print(f"[NEXT] python evaluate.py --model {ckpt_path} "
          f"--splits {os.path.join(args.out, 'splits.json')}")


if __name__ == "__main__":
    main()
