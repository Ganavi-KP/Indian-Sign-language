import os
import shutil
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.ensemble import ExtraTreesClassifier
from joblib import dump

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, Input
from tensorflow.keras.utils import to_categorical


# ============================================================
# PATHS
# ============================================================

BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

DATASET_PATH = os.path.join(
    BASE_DIR,
    "dataset",
    "isl_landmarks.csv"
)

MODELS_FOLDER = os.path.join(
    BASE_DIR,
    "models"
)

os.makedirs(
    MODELS_FOLDER,
    exist_ok=True
)

MODEL_PATH = os.path.join(
    MODELS_FOLDER,
    "model.h5"
)

LABELS_PATH = os.path.join(
    MODELS_FOLDER,
    "labels.npy"
)

OLD_MODEL_PATH = os.path.join(
    MODELS_FOLDER,
    "model_old.h5"
)

OLD_LABELS_PATH = os.path.join(
    MODELS_FOLDER,
    "labels_old.npy"
)

FOREST_PATH = os.path.join(
    MODELS_FOLDER,
    "forest.joblib",
)


def normalize_landmarks(raw_features):
    """Remove hand position and size from the 21 x 3 landmark input."""
    landmarks = np.asarray(raw_features, dtype=np.float32).reshape(-1, 21, 3)
    centered = landmarks - landmarks[:, 0:1, :]
    xy_span = np.ptp(centered[:, :, :2], axis=1)
    scale = np.maximum(np.max(xy_span, axis=1), 1e-6)
    normalized = centered / scale[:, None, None]
    return normalized.reshape(-1, 63).astype(np.float32)


def augment_normalized_landmarks(features, rng):
    """Create a camera-realistic variant of normalized hand landmarks.

    The collector records many neighboring video frames, so a random train /
    test split can look excellent while a live frame with slightly different
    landmark noise is classified incorrectly. Keep the same 63-value input
    contract, but teach the models to tolerate small landmark jitter and a
    small change in camera tilt.
    """
    landmarks = np.asarray(features, dtype=np.float32).reshape(-1, 21, 3)
    augmented = landmarks.copy()

    angles = rng.normal(0.0, 0.045, size=(len(landmarks), 1))
    cosine = np.cos(angles).astype(np.float32)
    sine = np.sin(angles).astype(np.float32)
    x_values = augmented[:, :, 0].copy()
    y_values = augmented[:, :, 1].copy()
    augmented[:, :, 0] = x_values * cosine - y_values * sine
    augmented[:, :, 1] = x_values * sine + y_values * cosine

    augmented[:, :, :2] += rng.normal(
        0.0,
        0.008,
        size=augmented[:, :, :2].shape,
    ).astype(np.float32)
    augmented[:, :, 2] += rng.normal(
        0.0,
        0.008,
        size=augmented[:, :, 2].shape,
    ).astype(np.float32)

    # Reapply the same scale normalization used for the camera path.
    return normalize_landmarks(augmented)


def mirror_normalized_landmarks(features):
    """Reflect normalized landmarks so either hand can use the same label."""
    landmarks = np.asarray(features, dtype=np.float32).reshape(-1, 21, 3)
    mirrored = landmarks.copy()
    mirrored[:, :, 0] *= -1.0
    return mirrored.reshape(-1, 63).astype(np.float32)


# ============================================================
# START
# ============================================================

print("\n==========================================")
print("       ISL SIGN RECOGNITION TRAINING")
print("==========================================")

print("\nDataset path:")
print(DATASET_PATH)


# ============================================================
# CHECK DATASET
# ============================================================

if not os.path.exists(DATASET_PATH):

    print("\nERROR: Dataset not found!")
    print(DATASET_PATH)

    print(
        "\nFirst run:"
    )

    print(
        "python training\\combine_dataset.py"
    )

    raise SystemExit(1)


# ============================================================
# LOAD DATASET
# ============================================================

print("\n==========================================")
print("LOADING DATASET")
print("==========================================")

data = pd.read_csv(
    DATASET_PATH,
    header=None,
    dtype=str,
    low_memory=False
)

print(
    "Dataset Shape:",
    data.shape
)


# ============================================================
# CHECK DATASET COLUMNS
# ============================================================

if data.shape[1] != 64:

    print("\nERROR: Wrong number of columns!")

    print(
        "Expected: 64 columns"
    )

    print(
        "63 landmark values + 1 label"
    )

    print(
        "Found:",
        data.shape[1]
    )

    raise SystemExit(1)


# ============================================================
# CONVERT LANDMARK FEATURES TO NUMBERS
# ============================================================

features = data.iloc[:, :63].apply(
    pd.to_numeric,
    errors="coerce"
)

labels = (
    data.iloc[:, 63]
    .astype(str)
    .str.strip()
)


# ============================================================
# REMOVE INVALID ROWS
# ============================================================

invalid_features = features.isna().any(
    axis=1
)

invalid_labels = (
    data.iloc[:, 63].isna()
    |
    (labels == "")
    |
    (labels.str.lower() == "nan")
)

invalid_rows = (
    invalid_features
    |
    invalid_labels
)


if invalid_rows.any():

    count = int(
        invalid_rows.sum()
    )

    print(
        "\nWARNING:",
        count,
        "invalid rows found."
    )

    print(
        "Removing invalid rows..."
    )

    features = features.loc[
        ~invalid_rows
    ].reset_index(
        drop=True
    )

    labels = labels.loc[
        ~invalid_rows
    ].reset_index(
        drop=True
    )


# ============================================================
# CREATE X AND Y
# ============================================================

X = features.to_numpy(
    dtype=np.float32
)

# Train on translation- and scale-invariant hand geometry.
X = normalize_landmarks(X)

y = labels.to_numpy(
    dtype=str
)


print("\nClean Features:")
print(X.shape)

print("\nTotal Samples:")
print(len(y))


# ============================================================
# SHOW CLASSES
# ============================================================

unique_labels, counts = np.unique(
    y,
    return_counts=True
)

print("\n==========================================")
print("CLASSES IN CURRENT DATASET")
print("==========================================")

print(
    "Total Classes:",
    len(unique_labels)
)

print()

for label, count in zip(
    unique_labels,
    counts
):

    print(
        f"{label:<20} : {count} samples"
    )


# ============================================================
# CHECK MINIMUM SAMPLES
# ============================================================

for label, count in zip(
    unique_labels,
    counts
):

    if count < 2:

        print(
            "\nERROR:"
        )

        print(
            f"'{label}' has only {count} sample."
        )

        print(
            "Each sign must have at least 2 samples."
        )

        raise SystemExit(1)


# ============================================================
# ENCODE LABELS
# ============================================================

print("\n==========================================")
print("ENCODING SIGN LABELS")
print("==========================================")

encoder = LabelEncoder()

y_encoded = encoder.fit_transform(
    y
)

# HOW has roughly twice as many collected rows as several other classes. Use
# balanced weights for the ANN so sample count does not become a shortcut for
# choosing HOW when a live hand is slightly noisy.
class_counts = np.bincount(y_encoded, minlength=len(encoder.classes_))
class_weights = {
    index: float(len(y) / (len(encoder.classes_) * max(count, 1)))
    for index, count in enumerate(class_counts)
}

# This array is the permanent ANN index map. The same ordered array is saved
# beside model.h5 below; inference must never rebuild it from a directory
# listing or from a different dataset order.
class_names = np.asarray(encoder.classes_, dtype=str)

print(
    "\nLabel mapping:"
)

for index, label in enumerate(
    encoder.classes_
):

    print(
        f"{index:>2}  ->  {label}"
    )


# ============================================================
# ONE-HOT ENCODING
# ============================================================

y_categorical = to_categorical(
    y_encoded,
    num_classes=len(
        encoder.classes_
    )
)


# ============================================================
# TRAIN / TEST SPLIT
# ============================================================

print("\n==========================================")
print("TRAIN / TEST SPLIT")
print("==========================================")

X_train, X_test, y_train, y_test = train_test_split(

    X,

    y_categorical,

    test_size=0.20,

    random_state=42,

    stratify=y_encoded

)

# Add realistic landmark variants only to the training side. The untouched
# test set remains a useful check against the original collected samples.
augmentation_rng = np.random.default_rng(42)
augmented_training_features = [X_train]
augmented_training_labels = [y_train]
for _ in range(2):
    augmented_training_features.append(
        augment_normalized_landmarks(X_train, augmentation_rng)
    )
    augmented_training_labels.append(y_train)

X_train_augmented = np.concatenate(augmented_training_features, axis=0)
y_train_augmented = np.concatenate(augmented_training_labels, axis=0)

# The collector may have captured one hand while the live user presents the
# other. Landmark x-coordinates are mirrored in that case, so include a clean
# mirrored copy in training instead of making handedness a hidden class cue.
X_train_augmented = np.concatenate(
    [X_train_augmented, mirror_normalized_landmarks(X_train)],
    axis=0,
)
y_train_augmented = np.concatenate(
    [y_train_augmented, y_train],
    axis=0,
)

print(
    "Training samples:",
    X_train.shape[0]
)

print(
    "Augmented training samples:",
    X_train_augmented.shape[0]
)

print(
    "Testing samples:",
    X_test.shape[0]
)


# ============================================================
# BUILD ANN MODEL
# ============================================================

print("\n==========================================")
print("BUILDING ANN MODEL")
print("==========================================")


model = Sequential([

    Input(
        shape=(63,)
    ),

    Dense(
        128,
        activation="relu"
    ),

    Dropout(
        0.30
    ),

    Dense(
        64,
        activation="relu"
    ),

    Dense(
        32,
        activation="relu"
    ),

    Dense(
        len(encoder.classes_),
        activation="softmax"
    )

])


# ============================================================
# COMPILE MODEL
# ============================================================

model.compile(

    optimizer="adam",

    loss="categorical_crossentropy",

    metrics=["accuracy"]

)


# ============================================================
# MODEL SUMMARY
# ============================================================

print("\n==========================================")
print("MODEL SUMMARY")
print("==========================================")

model.summary()


# ============================================================
# TRAIN MODEL
# ============================================================

print("\n==========================================")
print("TRAINING STARTED")
print("==========================================")

print(
    "\nMaximum training epochs: 20"
)

print(
    "Batch size: 32"
)

print(
    "\nThe model will train for 20 epochs and then STOP."
)

print(
    "Please wait...\n"
)


history = model.fit(

    X_train_augmented,

    y_train_augmented,

    epochs=20,

    batch_size=32,

    validation_data=(
        X_test,
        y_test
    ),

    class_weight=class_weights,

    # Plain epoch output avoids Windows console encoding failures caused by
    # Keras' Unicode progress bar.
    verbose=2

)


# ============================================================
# TRAINING FINISHED
# ============================================================

print("\n==========================================")
print("TRAINING FINISHED")
print("==========================================")


# ============================================================
# EVALUATE MODEL
# ============================================================

print("\n==========================================")
print("MODEL EVALUATION")
print("==========================================")

test_loss, test_accuracy = model.evaluate(

    X_test,

    y_test,

    verbose=0

)


print(
    "\nTest Loss:",
    test_loss
)

print(
    "Test Accuracy:",
    round(
        test_accuracy * 100,
        2
    ),
    "%"
)


# ============================================================
# PREDICTIONS
# ============================================================

print("\n==========================================")
print("CHECKING PREDICTIONS")
print("==========================================")

predictions = model.predict(

    X_test,

    verbose=0

)

predicted_classes = np.argmax(
    predictions,
    axis=1
)

actual_classes = np.argmax(
    y_test,
    axis=1
)


# ============================================================
# CLASSIFICATION REPORT
# ============================================================

print("\n==========================================")
print("CLASSIFICATION REPORT")
print("==========================================")

print(
    classification_report(

        actual_classes,

        predicted_classes,

        labels=np.arange(
            len(
                encoder.classes_
            )
        ),

        target_names=encoder.classes_,

        zero_division=0

    )
)


# ============================================================
# CONFUSION MATRIX
# ============================================================

print("\n==========================================")
print("CONFUSION MATRIX")
print("==========================================")

cm = confusion_matrix(

    actual_classes,

    predicted_classes,

    labels=np.arange(
        len(
            encoder.classes_
        )
    )

)

print(cm)


# ============================================================
# BACKUP OLD MODEL
# ============================================================

print("\n==========================================")
print("BACKING UP OLD MODEL")
print("==========================================")


if os.path.exists(MODEL_PATH):

    if os.path.exists(OLD_MODEL_PATH):

        os.remove(
            OLD_MODEL_PATH
        )

    shutil.copy2(
        MODEL_PATH,
        OLD_MODEL_PATH
    )

    print(
        "Old model backed up:"
    )

    print(
        OLD_MODEL_PATH
    )


if os.path.exists(LABELS_PATH):

    if os.path.exists(OLD_LABELS_PATH):

        os.remove(
            OLD_LABELS_PATH
        )

    shutil.copy2(
        LABELS_PATH,
        OLD_LABELS_PATH
    )

    print(
        "Old labels backed up:"
    )

    print(
        OLD_LABELS_PATH
    )


# ============================================================
# SAVE NEW LABELS
# ============================================================

print("\n==========================================")
print("SAVING NEW LABELS")
print("==========================================")

np.save(

    LABELS_PATH,

    class_names

)

print(
    "Labels saved:"
)

print(
    LABELS_PATH
)


# ============================================================
# SAVE NEW MODEL
# ============================================================

print("\n==========================================")
print("SAVING NEW MODEL")
print("==========================================")

model.save(

    MODEL_PATH,

    include_optimizer=False

)

# ExtraTrees is used as a second opinion at runtime. It handles the few
# visually similar signs more reliably than a single small ANN and still
# predicts quickly on CPU. Keep its class order identical to labels.npy.
forest = ExtraTreesClassifier(
    n_estimators=150,
    max_features=0.7,
    class_weight="balanced",
    n_jobs=1,
    random_state=42,
)
# Keep original examples plus one augmented copy so the correction model is
# less likely to overreact to a slightly noisy live landmark frame.
forest_features = np.concatenate(
    [
        X,
        augment_normalized_landmarks(X, augmentation_rng),
        mirror_normalized_landmarks(X),
        augment_normalized_landmarks(
            mirror_normalized_landmarks(X),
            augmentation_rng,
        ),
    ],
    axis=0,
)
forest_labels = np.concatenate(
    [y_encoded, y_encoded, y_encoded, y_encoded],
    axis=0,
)
forest.fit(forest_features, forest_labels)
dump(forest, FOREST_PATH)
print("Correction model saved:")
print(FOREST_PATH)

# Fail the training command if the two artifacts could not be produced with
# the same output count and exact class order.
saved_labels = np.load(LABELS_PATH, allow_pickle=False).astype(str).tolist()
if int(model.output_shape[-1]) != len(saved_labels):
    raise RuntimeError(
        "Saved model output count does not match saved labels.npy."
    )
if saved_labels != class_names.tolist():
    raise RuntimeError(
        "Saved labels.npy order does not match the model training order."
    )

print("Verified model.h5 and labels.npy use the same class-index order.")

print(
    "Model saved:"
)

print(
    MODEL_PATH
)


# ============================================================
# FINAL RESULT
# ============================================================

print("\n==========================================")
print("       TRAINING COMPLETED")
print("==========================================")

print(
    "\nTotal samples:",
    len(y)
)

print(
    "Total classes:",
    len(encoder.classes_)
)

print(
    "Training samples:",
    len(X_train)
)

print(
    "Testing samples:",
    len(X_test)
)

print(
    "Final test accuracy:",
    round(
        test_accuracy * 100,
        2
    ),
    "%"
)


print("\n==========================================")
print("FINAL CLASSES")
print("==========================================")

for index, label in enumerate(
    encoder.classes_
):

    print(
        f"{index:>2} -> {label}"
    )


print("\n==========================================")
print("FILES SAVED")
print("==========================================")

print(
    "\nModel:"
)

print(
    MODEL_PATH
)

print(
    "\nLabels:"
)

print(
    LABELS_PATH
)

print("\n==========================================")
print("DONE")
print("==========================================")
