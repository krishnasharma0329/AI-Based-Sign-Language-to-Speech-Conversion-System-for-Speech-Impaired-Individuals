"""
trainer.py
----------
Collect landmark data for custom gestures and train a
Random-Forest classifier.

Usage (CLI)
-----------
  # 1. Collect samples for each gesture label
  python trainer.py collect --label thumbs_up --samples 200

  # 2. Train after collecting all labels
  python trainer.py train

  # 3. Evaluate
  python trainer.py eval
"""

import os
import sys
import csv
import time
import argparse
import numpy as np

DATA_DIR   = "data"
MODEL_PATH = "models/gesture_rf.pkl"
DATA_FILE  = os.path.join(DATA_DIR, "landmarks.csv")


# ---------------------------------------------------------------------------
# Data collection
# ---------------------------------------------------------------------------

def collect(label: str, n_samples: int = 200, camera: int = 0):
    """
    Open webcam, detect hand, save landmark rows to CSV.
    Press SPACE to capture a frame, Q to quit early.
    """
    import cv2
    from gesture_engine import HandLandmarkExtractor

    os.makedirs(DATA_DIR, exist_ok=True)
    extractor = HandLandmarkExtractor()
    cap = cv2.VideoCapture(camera)
    collected = 0

    print(f"\nCollecting {n_samples} samples for gesture: '{label}'")
    print("Press SPACE to capture | Q to quit\n")

    with open(DATA_FILE, "a", newline="") as f:
        writer = csv.writer(f)

        while collected < n_samples:
            ret, frame = cap.read()
            if not ret:
                break
            frame = cv2.flip(frame, 1)
            flat_pts, annotated = extractor.extract(frame)

            # HUD
            pct  = int(collected / n_samples * 100)
            bar  = "█" * (pct // 5) + "░" * (20 - pct // 5)
            cv2.putText(annotated, f"Label: {label}  [{bar}] {collected}/{n_samples}",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 120), 2)
            cv2.putText(annotated, "SPACE=capture  Q=quit",
                        (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
            cv2.imshow("Data Collector", annotated)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord(" ") and flat_pts is not None:
                row = [label] + flat_pts.tolist()
                writer.writerow(row)
                collected += 1
                print(f"  Captured {collected}/{n_samples}", end="\r")

    cap.release()
    extractor.close()
    cv2.destroyAllWindows()
    print(f"\nDone. {collected} samples saved for '{label}'.")


# ---------------------------------------------------------------------------
# Model training
# ---------------------------------------------------------------------------

def train():
    """Load CSV, train Random Forest, save model with label map."""
    from sklearn.ensemble         import RandomForestClassifier, GradientBoostingClassifier
    from sklearn.model_selection  import cross_val_score, train_test_split
    from sklearn.preprocessing    import LabelEncoder
    from sklearn.pipeline         import Pipeline
    from sklearn.preprocessing    import StandardScaler
    import joblib

    if not os.path.exists(DATA_FILE):
        print(f"No data file found at {DATA_FILE}. Collect samples first.")
        return

    rows = []
    with open(DATA_FILE) as f:
        reader = csv.reader(f)
        for row in reader:
            if row:
                rows.append(row)

    print(f"Loaded {len(rows)} samples.")
    labels_raw = [r[0] for r in rows]
    X = np.array([[float(v) for v in r[1:]] for r in rows])

    le = LabelEncoder()
    y  = le.fit_transform(labels_raw)
    label_map = {int(i): name for i, name in enumerate(le.classes_)}
    print(f"Classes: {label_map}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)

    clf = Pipeline([
        ("scaler", StandardScaler()),
        ("rf",     RandomForestClassifier(
            n_estimators=200, max_depth=None,
            min_samples_leaf=2, random_state=42, n_jobs=-1)),
    ])
    clf.fit(X_train, y_train)

    cv_scores = cross_val_score(clf, X, y, cv=5)
    test_acc  = clf.score(X_test, y_test)

    print(f"Test accuracy    : {test_acc:.3f}")
    print(f"CV accuracy      : {cv_scores.mean():.3f} ± {cv_scores.std():.3f}")

    os.makedirs("models", exist_ok=True)
    joblib.dump({"model": clf, "label_map": label_map}, MODEL_PATH)
    print(f"Model saved → {MODEL_PATH}")


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def evaluate():
    """Print per-class metrics."""
    from sklearn.metrics import classification_report
    from sklearn.preprocessing import LabelEncoder
    import joblib

    if not os.path.exists(MODEL_PATH):
        print("No model found. Train first.")
        return

    rows = []
    with open(DATA_FILE) as f:
        for row in csv.reader(f):
            if row:
                rows.append(row)

    labels_raw = [r[0] for r in rows]
    X          = np.array([[float(v) for v in r[1:]] for r in rows])
    payload    = joblib.load(MODEL_PATH)
    clf        = payload["model"]
    label_map  = payload["label_map"]

    le = LabelEncoder()
    le.classes_ = np.array([label_map[i] for i in sorted(label_map)])
    y  = le.transform(labels_raw)

    y_pred = clf.predict(X)
    print(classification_report(y, y_pred, target_names=le.classes_))


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Gesture Training Tool")
    sub    = parser.add_subparsers(dest="cmd")

    p_collect = sub.add_parser("collect", help="Collect gesture samples")
    p_collect.add_argument("--label",   required=True)
    p_collect.add_argument("--samples", type=int, default=200)
    p_collect.add_argument("--camera",  type=int, default=0)

    sub.add_parser("train", help="Train model from collected data")
    sub.add_parser("eval",  help="Evaluate trained model")

    args = parser.parse_args()
    if args.cmd == "collect":
        collect(args.label, args.samples, args.camera)
    elif args.cmd == "train":
        train()
    elif args.cmd == "eval":
        evaluate()
    else:
        parser.print_help()
