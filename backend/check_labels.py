"""Verify the model, labels, correction model, dataset, and translations."""

import csv
from pathlib import Path

from joblib import load as load_joblib
import numpy as np
from tensorflow.keras.models import load_model

from translator import KNOWN_PHRASES, KNOWN_TRANSLATIONS


PROJECT_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_DIR / "models" / "model.h5"
LABELS_PATH = PROJECT_DIR / "models" / "labels.npy"
FOREST_PATH = PROJECT_DIR / "models" / "forest.joblib"
DATASET_DIR = PROJECT_DIR / "dataset"


def read_dataset_labels():
    labels = set()
    for csv_path in sorted(DATASET_DIR.glob("*.csv")):
        with csv_path.open("r", newline="", encoding="utf-8") as file:
            for row in csv.reader(file):
                if len(row) == 64 and row[-1].strip():
                    labels.add(row[-1].strip())
    return labels


def uses_only_kannada_script(text):
    """Reject accidental Devanagari or Latin characters in Kannada output."""
    allowed_punctuation = set(",.?!")
    return all(
        character.isspace()
        or 0x0C80 <= ord(character) <= 0x0CFF
        or character in allowed_punctuation
        for character in text
    )


model = load_model(str(MODEL_PATH), compile=False)
forest = load_joblib(FOREST_PATH)
labels = [str(value).strip() for value in np.load(
    LABELS_PATH,
    allow_pickle=False,
).tolist()]
dataset_labels = read_dataset_labels()

output_count = int(model.output_shape[-1])
label_set = set(labels)
expected_order = sorted(label_set)

print("Model:", MODEL_PATH)
print("Labels:", LABELS_PATH)
print("Input features:", model.input_shape[-1])
print("Model output count:", output_count)
print("Label count:", len(labels))
print("Output count matches labels:", output_count == len(labels))
forest_matches = (
    forest.n_features_in_ == 63
    and forest.n_classes_ == len(labels)
    and np.array_equal(
        np.asarray(forest.classes_, dtype=np.int64),
        np.arange(len(labels), dtype=np.int64),
    )
)
print("Correction model features:", forest.n_features_in_)
print("Correction model classes:", forest.n_classes_)
print("Correction model matches labels:", forest_matches)
print("Labels are unique:", len(label_set) == len(labels))
print("Dataset class count:", len(dataset_labels))
print("Dataset classes match labels:", dataset_labels == label_set)
print("LabelEncoder order is preserved:", labels == expected_order)
print(
    "Every dataset class has a local translation:",
    dataset_labels <= set(KNOWN_TRANSLATIONS),
)
translations_complete = all(
    {"kn", "hi"} <= set(KNOWN_TRANSLATIONS.get(label, {}))
    for label in dataset_labels
)
print(
    "Every dataset class has Kannada and Hindi text:",
    translations_complete,
)
kannada_script_valid = all(
    uses_only_kannada_script(translation.get("kn", ""))
    for translation in (
        list(KNOWN_TRANSLATIONS.values())
        + list(KNOWN_PHRASES.values())
    )
)
print(
    "Kannada translations and phrases use Kannada script:",
    kannada_script_valid,
)
print("\nIndex mapping used by the ANN:")
for index, label in enumerate(labels):
    print(f"{index:02d}: {label}")

checks_passed = all(
    (
        model.input_shape[-1] == 63,
        output_count == len(labels),
        forest_matches,
        len(label_set) == len(labels),
        dataset_labels == label_set,
        labels == expected_order,
        dataset_labels <= set(KNOWN_TRANSLATIONS),
        translations_complete,
        kannada_script_valid,
    )
)

if not checks_passed:
    raise SystemExit("ERROR: model/labels/dataset validation failed.")

print(
    "\nPASS: model.h5, labels.npy, forest.joblib, dataset, and "
    "translations are synchronized."
)
