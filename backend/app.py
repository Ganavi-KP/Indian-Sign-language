"""Flask backend for low-latency ISL recognition.

The runtime uses MediaPipe Hands -> normalized 63-landmark features ->
an ANN/ExtraTrees/reference ensemble. It adds strict artifact checks, unknown
rejection, temporal smoothing, and versioned translation state.
"""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
import csv
from pathlib import Path
import threading
import time

import cv2
from flask import Flask, jsonify, request, send_file
from flask_cors import CORS
from joblib import load as load_joblib
import mediapipe as mp
import numpy as np
from tensorflow.keras.models import load_model

from translator import translate_text
from tts import text_to_speech


app = Flask(__name__)
CORS(app)

BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent
MODEL_PATH = PROJECT_DIR / "models" / "model.h5"
LABELS_PATH = PROJECT_DIR / "models" / "labels.npy"
FOREST_PATH = PROJECT_DIR / "models" / "forest.joblib"
DATASET_DIR = PROJECT_DIR / "dataset"

UNKNOWN_LABEL = "Unknown"

# Require two agreeing frames so a single noisy landmark frame cannot turn one
# sign into a different word. Two frames keep a new sign responsive on slower
# cameras while still filtering the usual one-frame landmark spikes.
CONFIDENCE_THRESHOLD = 0.60
PREDICTION_MARGIN_THRESHOLD = 0.10
SMOOTHING_WINDOW = 2
SMOOTHING_MIN_MATCHES = 2
# The smoothing/consensus gate already requires two consecutive clear frames.
# Keep the acceptance counter at one so it does not add another hidden delay.
STABLE_FRAMES_REQUIRED = 1
# Do not make the signer hold every next sign for five extra frames. A new
# sign still has to pass the same confidence, margin, and two-frame consensus
# checks as the first sign, so this only removes unnecessary transition delay.
CHANGED_SIGN_FRAMES_REQUIRED = 1

MIN_HAND_SIZE = 0.05
HAND_RELEASE_SECONDS = 0.35
# Match the resolution used by training/collect_data.py. Landmark coordinates
# are normalized later, but MediaPipe is more reliable when it sees the same
# image detail that was used to create the training CSV files.
FRAME_WIDTH = 640
FRAME_HEIGHT = 480


def clean_label(value):
    """Return a dataset label without changing spelling or punctuation."""
    if isinstance(value, bytes):
        value = value.decode("utf-8", errors="strict")
    label = str(value).strip()
    if not label or label.lower() == "nan":
        raise RuntimeError("labels.npy contains an empty label")
    return label


def dataset_labels():
    """Read labels from CSV files without importing pandas at runtime."""
    found = set()

    for csv_path in sorted(DATASET_DIR.glob("*.csv")):
        try:
            with csv_path.open("r", newline="", encoding="utf-8") as file:
                for row in csv.reader(file):
                    if len(row) == 64:
                        label = str(row[-1]).strip()
                        if label and label.lower() != "nan":
                            found.add(label)
        except (OSError, UnicodeError) as error:
            raise RuntimeError(
                f"Could not read dataset file {csv_path}: {error}"
            ) from error

    return found


def normalize_landmarks(raw_features):
    """Apply the same wrist-origin/hand-size transform used during training."""
    landmarks = np.asarray(raw_features, dtype=np.float32).reshape(-1, 21, 3)
    centered = landmarks - landmarks[:, 0:1, :]
    xy_span = np.ptp(centered[:, :, :2], axis=1)
    scale = np.maximum(np.max(xy_span, axis=1), 1e-6)
    normalized = centered / scale[:, None, None]
    return normalized.reshape(-1, 63).astype(np.float32)


def load_reference_features(verified_labels):
    """Load normalized training examples for a fast nearest-example vote."""
    label_to_index = {
        label: index for index, label in enumerate(verified_labels)
    }
    feature_rows = []
    class_indices = []

    for csv_path in sorted(DATASET_DIR.glob("*.csv")):
        if csv_path.name.lower() == "isl_landmarks.csv":
            continue
        try:
            with csv_path.open("r", newline="", encoding="utf-8") as file:
                for row in csv.reader(file):
                    if len(row) != 64:
                        continue
                    label = str(row[-1]).strip()
                    if label not in label_to_index:
                        continue
                    try:
                        raw = np.asarray(row[:63], dtype=np.float32).reshape(1, 63)
                    except (TypeError, ValueError):
                        continue
                    if not np.isfinite(raw).all():
                        continue
                    feature_rows.append(normalize_landmarks(raw)[0])
                    class_indices.append(label_to_index[label])
        except (OSError, UnicodeError) as error:
            raise RuntimeError(
                f"Could not load reference data from {csv_path}: {error}"
            ) from error

    if not feature_rows:
        return (
            np.empty((0, 63), dtype=np.float32),
            np.empty((0,), dtype=np.int32),
        )

    return (
        np.asarray(feature_rows, dtype=np.float32),
        np.asarray(class_indices, dtype=np.int32),
    )


def load_verified_artifacts():
    """Load the classifiers and refuse to run if any class map is unsafe."""
    if not MODEL_PATH.exists():
        raise RuntimeError(f"Missing model file: {MODEL_PATH}")
    if not LABELS_PATH.exists():
        raise RuntimeError(f"Missing labels file: {LABELS_PATH}")

    loaded_labels = np.load(LABELS_PATH, allow_pickle=False)
    if loaded_labels.ndim != 1:
        raise RuntimeError("labels.npy must be a one-dimensional class list")

    verified_labels = tuple(clean_label(label) for label in loaded_labels.tolist())
    if len(set(verified_labels)) != len(verified_labels):
        raise RuntimeError("labels.npy contains duplicate class labels")

    model = load_model(str(MODEL_PATH), compile=False)
    output_count = int(model.output_shape[-1])
    if output_count != len(verified_labels):
        raise RuntimeError(
            "model.h5 and labels.npy are not synchronized: "
            f"model has {output_count} outputs but labels.npy has "
            f"{len(verified_labels)} labels"
        )

    trained_labels = dataset_labels()
    label_set = set(verified_labels)
    if trained_labels and trained_labels != label_set:
        missing_from_labels = sorted(trained_labels - label_set)
        labels_not_in_dataset = sorted(label_set - trained_labels)
        raise RuntimeError(
            "Dataset/model class mismatch. "
            f"Missing from labels.npy: {missing_from_labels}; "
            f"not present in dataset: {labels_not_in_dataset}"
        )

    forest = None
    if FOREST_PATH.exists():
        forest = load_joblib(FOREST_PATH)
        forest_classes = np.asarray(
            getattr(forest, "classes_", []),
            dtype=np.int64,
        )
        if (
            getattr(forest, "n_features_in_", None) != 63
            or getattr(forest, "n_classes_", None) != len(verified_labels)
            or not np.array_equal(
                forest_classes,
                np.arange(len(verified_labels), dtype=np.int64),
            )
        ):
            raise RuntimeError(
                "forest.joblib does not use the same 63-feature and class "
                "index format as model.h5 and labels.npy"
            )

    # Keep the existing 63-value input format and warm up TensorFlow before
    # the first camera request.
    model(np.zeros((1, 63), dtype=np.float32), training=False)

    print(f"Loaded model: {MODEL_PATH}")
    reference_features, reference_classes = load_reference_features(
        verified_labels
    )

    print(f"Verified {len(verified_labels)} model classes:")
    for index, label in enumerate(verified_labels):
        print(f"  {index:02d}: {label}")
    print(f"Loaded {len(reference_features)} nearest-example references")
    print(
        "Loaded ExtraTrees correction model: "
        f"{FOREST_PATH.exists()}"
    )

    return (
        model,
        verified_labels,
        reference_features,
        reference_classes,
        forest,
    )


(
    model,
    labels,
    reference_features,
    reference_classes,
    forest_model,
) = load_verified_artifacts()


# MediaPipe is stateful in video mode, so it is shared and protected by the
# recognition lock.
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    # collect_data.py uses MediaPipe's default complexity (1). Keep inference
    # on the same landmark model so GOOD and READING are not represented by a
    # different set of hand coordinates at runtime.
    model_complexity=1,
    max_num_hands=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5,
)


# Recognition is never blocked by translation or speech. Multiple translation
# jobs may exist briefly, but their job id makes only the newest one committable.
translation_executor = ThreadPoolExecutor(
    max_workers=3,
    thread_name_prefix="isl-translation",
)
tts_executor = ThreadPoolExecutor(
    max_workers=2,
    thread_name_prefix="isl-tts",
)

state_lock = threading.RLock()
recognition_lock = threading.Lock()
translation_cache_lock = threading.Lock()

sentence = []
last_translation_kn = ""
last_translation_hi = ""
translated_sentence = ""
last_scheduled_sentence = ""
pending_language_text = ""
language_job_id = 0
session_id = 0
recognition_sequence = 0
latest_received_frame_id = 0

translation_cache = {}

live_prediction = UNKNOWN_LABEL
live_confidence = 0.0
prediction_history = deque(maxlen=SMOOTHING_WINDOW)
candidate_index = None
candidate_count = 0
last_accepted_word = ""
hand_is_present = False
last_hand_time = 0.0


def sentence_text():
    return " ".join(sentence)


def prediction_margin(probabilities):
    if len(probabilities) < 2:
        return 1.0
    top_two = np.partition(probabilities, -2)[-2:]
    return float(np.max(top_two) - np.min(top_two))


def nearest_example_probabilities(features):
    """Return a small weighted vote from the closest collected hand shapes."""
    if len(reference_features) == 0:
        return None

    distances = np.sum(
        np.square(reference_features - features),
        axis=1,
    )
    neighbor_count = min(5, len(distances))
    nearest_indices = np.argpartition(
        distances,
        neighbor_count - 1,
    )[:neighbor_count]
    weights = 1.0 / np.maximum(distances[nearest_indices], 1e-6)
    probabilities = np.zeros(len(labels), dtype=np.float32)
    np.add.at(
        probabilities,
        reference_classes[nearest_indices],
        weights.astype(np.float32),
    )
    probabilities /= np.sum(probabilities)
    return probabilities


def fuse_prediction_probabilities(
    model_probabilities,
    forest_probabilities,
    nearest_probabilities,
):
    """Combine classifiers without allowing one model to overrule both others.

    ExtraTrees is useful for correcting the ANN on visually similar signs, but
    it can be very confident on a live landmark shape that is between two
    classes.  Let the two agreeing sources receive most of the weight.  The
    returned consensus class is also used by the temporal gate below, so a
    disagreement cannot be accepted as a new word just because its blended
    probability happens to be high.
    """
    sources = [model_probabilities]
    if forest_probabilities is not None:
        sources.append(forest_probabilities)
    if nearest_probabilities is not None:
        sources.append(nearest_probabilities)

    source_indices = [int(np.argmax(source)) for source in sources]
    vote_counts = {
        index: source_indices.count(index)
        for index in set(source_indices)
    }
    majority_index, majority_count = max(
        vote_counts.items(),
        key=lambda item: item[1],
    )

    if forest_probabilities is None and nearest_probabilities is None:
        return (
            np.asarray(model_probabilities, dtype=np.float32),
            int(np.argmax(model_probabilities)),
        )

    model_index = int(np.argmax(model_probabilities))
    forest_index = (
        int(np.argmax(forest_probabilities))
        if forest_probabilities is not None
        else None
    )
    nearest_index = (
        int(np.argmax(nearest_probabilities))
        if nearest_probabilities is not None
        else None
    )

    if forest_probabilities is None:
        # Only the ANN and nearest-example vote are available.
        if model_index == nearest_index:
            probabilities = (
                0.65 * model_probabilities
                + 0.35 * nearest_probabilities
            )
        else:
            probabilities = (
                0.55 * model_probabilities
                + 0.45 * nearest_probabilities
            )
    elif nearest_probabilities is None:
        # Only the ANN and correction model are available.
        if model_index == forest_index:
            probabilities = (
                0.60 * model_probabilities
                + 0.40 * forest_probabilities
            )
        else:
            probabilities = (
                0.55 * model_probabilities
                + 0.45 * forest_probabilities
            )
    elif model_index == nearest_index:
        # Give the agreeing ANN/reference pair most of the weight.
        probabilities = (
            0.50 * model_probabilities
            + 0.15 * forest_probabilities
            + 0.35 * nearest_probabilities
        )
    elif model_index == forest_index:
        probabilities = (
            0.50 * model_probabilities
            + 0.35 * forest_probabilities
            + 0.15 * nearest_probabilities
        )
    elif forest_index == nearest_index:
        probabilities = (
            0.15 * model_probabilities
            + 0.35 * forest_probabilities
            + 0.50 * nearest_probabilities
        )
    else:
        # If all three disagree, retain a conservative ANN-first blend. The
        # agreement gate keeps this from being accepted as a new word.
        probabilities = (
            0.55 * model_probabilities
            + 0.30 * forest_probabilities
            + 0.15 * nearest_probabilities
        )

    probabilities = np.asarray(probabilities, dtype=np.float32)
    total = float(np.sum(probabilities))
    if total > 0:
        probabilities /= total
    consensus_index = majority_index if majority_count >= 2 else None
    return probabilities, consensus_index


def reset_prediction_tracking(reset_acceptance=False):
    """Reset the current gesture, not the sentence already built."""
    global candidate_index
    global candidate_count
    global live_prediction
    global live_confidence
    global last_accepted_word
    global hand_is_present

    candidate_index = None
    candidate_count = 0
    prediction_history.clear()
    live_prediction = UNKNOWN_LABEL
    live_confidence = 0.0
    hand_is_present = False

    if reset_acceptance:
        last_accepted_word = ""


def register_no_hand(now):
    """Show Unknown without releasing a held sign too quickly."""
    global last_hand_time

    reset_prediction_tracking(reset_acceptance=False)
    if last_hand_time and now - last_hand_time >= HAND_RELEASE_SECONDS:
        reset_prediction_tracking(reset_acceptance=True)
        last_hand_time = 0.0


def empty_recognition_result():
    return {
        "sentence": sentence_text(),
        "display_prediction": UNKNOWN_LABEL,
        "confidence": 0.0,
        "prediction_ready": False,
    }


def current_state():
    """Return one coherent snapshot for both /state and stale requests."""
    with state_lock:
        english = sentence_text()
        translated = translated_sentence == english and bool(english)
        return {
            "prediction": live_prediction,
            "display_prediction": live_prediction,
            "confidence": round(live_confidence, 3),
            "prediction_ready": False,
            "english": english,
            "kannada": last_translation_kn if translated else "",
            "hindi": last_translation_hi if translated else "",
            "translation_pending": bool(english)
            and translated_sentence != english,
            "translated_sentence": translated_sentence,
            "session": session_id,
            "recognition_sequence": recognition_sequence,
        }


def recognize_image(frame, expected_session_id=None, request_frame_id=None):
    """Process one frame and append only a stable, known class."""
    global latest_received_frame_id
    global live_prediction
    global live_confidence
    global candidate_index
    global candidate_count
    global last_accepted_word
    global hand_is_present
    global last_hand_time
    global sentence

    if frame is None:
        with state_lock:
            register_no_hand(time.monotonic())
            return empty_recognition_result()

    frame = cv2.resize(
        frame,
        (FRAME_WIDTH, FRAME_HEIGHT),
        interpolation=cv2.INTER_AREA,
    )
    # The training collector mirrored the camera before extracting landmarks.
    # Keep that preprocessing exactly the same at inference time.
    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    rgb.flags.writeable = False

    with recognition_lock:
        with state_lock:
            if (
                expected_session_id is not None
                and expected_session_id != session_id
            ):
                return empty_recognition_result()
            if (
                request_frame_id is not None
                and request_frame_id < latest_received_frame_id
            ):
                return empty_recognition_result()

        result = hands.process(rgb)

        if not result.multi_hand_landmarks:
            with state_lock:
                register_no_hand(time.monotonic())
                return empty_recognition_result()

        hand = result.multi_hand_landmarks[0]
        x_values = [point.x for point in hand.landmark]
        y_values = [point.y for point in hand.landmark]
        hand_size = max(
            max(x_values) - min(x_values),
            max(y_values) - min(y_values),
        )

        if hand_size < MIN_HAND_SIZE:
            with state_lock:
                register_no_hand(time.monotonic())
                return empty_recognition_result()

        raw_features = np.asarray(
            [
                coordinate
                for point in hand.landmark
                for coordinate in (point.x, point.y, point.z)
            ],
            dtype=np.float32,
        ).reshape(1, 63)
        features = normalize_landmarks(raw_features)

        model_probabilities = np.asarray(
            model(features, training=False).numpy()[0],
            dtype=np.float32,
        )
        if forest_model is not None:
            forest_probabilities = np.asarray(
                forest_model.predict_proba(features)[0],
                dtype=np.float32,
            )
        else:
            forest_probabilities = None
        nearest_probabilities = nearest_example_probabilities(features)
        probabilities, component_consensus_index = (
            fuse_prediction_probabilities(
                model_probabilities,
                forest_probabilities,
                nearest_probabilities,
            )
        )

    now = time.monotonic()

    with state_lock:
        # A newer request may have arrived while MediaPipe/ANN was running.
        # Do not allow an older frame to mutate the sentence.
        if (
            request_frame_id is not None
            and request_frame_id < latest_received_frame_id
        ):
            return empty_recognition_result()
        if expected_session_id is not None and expected_session_id != session_id:
            return empty_recognition_result()

        hand_is_present = True
        last_hand_time = now
        prediction_history.append(probabilities)

        averaged_probabilities = np.mean(
            np.asarray(prediction_history),
            axis=0,
        )
        smoothed_index = int(np.argmax(averaged_probabilities))
        smoothed_confidence = float(averaged_probabilities[smoothed_index])
        candidate_prediction = (
            labels[smoothed_index]
            if 0 <= smoothed_index < len(labels)
            else UNKNOWN_LABEL
        )
        smoothed_margin = prediction_margin(averaged_probabilities)
        recent_indices = [
            int(np.argmax(item)) for item in prediction_history
        ]
        consensus_count = recent_indices.count(smoothed_index)
        live_confidence = smoothed_confidence
        prediction_is_clear = (
            len(prediction_history) >= SMOOTHING_WINDOW
            and smoothed_confidence >= CONFIDENCE_THRESHOLD
            and smoothed_margin >= PREDICTION_MARGIN_THRESHOLD
            and consensus_count >= SMOOTHING_MIN_MATCHES
            and component_consensus_index == smoothed_index
            and 0 <= smoothed_index < len(labels)
        )

        if not prediction_is_clear:
            candidate_index = None
            candidate_count = 0
            # Do not show a disputed class as if it were already recognized.
            # A clear candidate is shown while it waits for temporal
            # consensus; a classifier disagreement is explicitly Unknown.
            live_prediction = (
                candidate_prediction
                if component_consensus_index == smoothed_index
                else UNKNOWN_LABEL
            )
            return {
                "sentence": sentence_text(),
                "display_prediction": live_prediction,
                "confidence": round(smoothed_confidence, 3),
                "prediction_ready": False,
            }

        word = labels[smoothed_index]

        # A held sign is already accepted. Do not append it again and do not
        # let an unstable transition overwrite the visible prediction.
        if word == last_accepted_word:
            candidate_index = None
            candidate_count = 0
            live_prediction = last_accepted_word
            return {
                "sentence": sentence_text(),
                "display_prediction": live_prediction,
                "confidence": round(smoothed_confidence, 3),
                "prediction_ready": False,
            }

        if candidate_index == smoothed_index:
            candidate_count += 1
        else:
            candidate_index = smoothed_index
            candidate_count = 1

        required_frames = (
            STABLE_FRAMES_REQUIRED
            if not last_accepted_word
            else CHANGED_SIGN_FRAMES_REQUIRED
        )
        stable_prediction = candidate_count >= required_frames

        if stable_prediction:
            live_prediction = word
            sentence.append(word)
            last_accepted_word = word
            candidate_index = None
            candidate_count = 0
            print(
                f"Accepted: {word} "
                f"(confidence={smoothed_confidence:.2f}, "
                f"margin={smoothed_margin:.2f})"
            )
            print("Sentence:", sentence_text())
            return {
                "sentence": sentence_text(),
                "display_prediction": word,
                "confidence": round(smoothed_confidence, 3),
                "prediction_ready": True,
            }

        return {
            "sentence": sentence_text(),
            # Expose the current candidate while keeping it out of the
            # sentence until the stability gate accepts it.
            "display_prediction": candidate_prediction,
            "confidence": round(smoothed_confidence, 3),
            "prediction_ready": False,
        }


def is_current_language_job(text, active_session_id, active_job_id):
    with state_lock:
        return (
            session_id == active_session_id
            and language_job_id == active_job_id
            and sentence_text() == text
        )


def translate_cached(text, target_language):
    cache_key = (text, target_language)
    with translation_cache_lock:
        cached = translation_cache.get(cache_key)
    if cached is not None:
        return cached

    translated = translate_text(text, target_language)
    if translated:
        with translation_cache_lock:
            translation_cache[cache_key] = translated
    return translated


def generate_latest_speech(text, active_session_id, active_job_id):
    """Generate background audio only while the sentence is still current."""
    if not is_current_language_job(text, active_session_id, active_job_id):
        return
    try:
        text_to_speech(text, "en")
        if not is_current_language_job(text, active_session_id, active_job_id):
            return
        with state_lock:
            kannada = last_translation_kn
            hindi = last_translation_hi
        if kannada:
            text_to_speech(kannada, "kn")
        if hindi and is_current_language_job(
            text, active_session_id, active_job_id
        ):
            text_to_speech(hindi, "hi")
    except Exception as error:
        print("Speech generation error:", error)


def update_language_outputs(text, active_session_id, active_job_id):
    """Commit translations only if no newer sentence has superseded them."""
    global last_translation_kn
    global last_translation_hi
    global translated_sentence
    global pending_language_text

    if not is_current_language_job(text, active_session_id, active_job_id):
        return

    # Translate each language independently. A failure in one optional
    # language must never erase a valid translation in the other language.
    try:
        kannada = translate_cached(text, "kn")
    except Exception as error:
        print("Kannada translation error:", error)
        kannada = ""
    try:
        hindi = translate_cached(text, "hi")
    except Exception as error:
        print("Hindi translation error:", error)
        hindi = ""

    if not is_current_language_job(text, active_session_id, active_job_id):
        return

    with state_lock:
        last_translation_kn = kannada
        last_translation_hi = hindi
        translated_sentence = text
        pending_language_text = ""

    # TTS is submitted after UI state is committed and never holds the
    # recognition lock.
    tts_executor.submit(
        generate_latest_speech,
        text,
        active_session_id,
        active_job_id,
    )


def schedule_language_outputs(text, active_session_id):
    global last_translation_kn
    global last_translation_hi
    global translated_sentence
    global pending_language_text
    global language_job_id
    global last_scheduled_sentence

    if not text:
        return

    with state_lock:
        # Recognition can finish another frame between the camera response and
        # this worker submission. Never schedule an older sentence after a
        # newer stable word has already been appended.
        if sentence_text() != text:
            return
        if text == last_scheduled_sentence and (
            pending_language_text == text or translated_sentence == text
        ):
            return

        last_scheduled_sentence = text
        last_translation_kn = ""
        last_translation_hi = ""
        translated_sentence = ""
        pending_language_text = text
        language_job_id += 1
        active_job_id = language_job_id

    # Translation is local for every trained class and runs outside the
    # camera request, so it cannot delay sign recognition.
    translation_executor.submit(
        update_language_outputs,
        text,
        active_session_id,
        active_job_id,
    )


@app.route("/recognize", methods=["POST"])
def recognize():
    global recognition_sequence
    global latest_received_frame_id

    if "image" not in request.files:
        return jsonify(current_state())

    requested_session = request.form.get("session", "").strip()
    expected_session_id = None
    if requested_session:
        try:
            expected_session_id = int(requested_session)
        except ValueError:
            expected_session_id = None

    requested_frame = request.form.get("frame_id", "").strip()
    request_frame_id = None
    if requested_frame:
        try:
            request_frame_id = int(requested_frame)
        except ValueError:
            request_frame_id = None

    with state_lock:
        if (
            expected_session_id is not None
            and expected_session_id != session_id
        ):
            return jsonify(current_state())

        if (
            request_frame_id is not None
            and request_frame_id <= latest_received_frame_id
        ):
            return jsonify(current_state())
        if request_frame_id is not None:
            latest_received_frame_id = request_frame_id

    image_bytes = np.frombuffer(request.files["image"].read(), np.uint8)
    frame = cv2.imdecode(image_bytes, cv2.IMREAD_COLOR)
    recognition = recognize_image(
        frame,
        expected_session_id=expected_session_id,
        request_frame_id=request_frame_id,
    )

    with state_lock:
        if (
            expected_session_id is not None
            and expected_session_id != session_id
        ):
            return jsonify(current_state())

        recognition_sequence += 1
        current_sequence = recognition_sequence
        active_session_id = session_id
        english = recognition["sentence"]
        accepted_new_word = recognition["prediction_ready"]

    if accepted_new_word:
        schedule_language_outputs(english, active_session_id)

    with state_lock:
        translated = translated_sentence == english and bool(english)
        return jsonify(
            {
                "prediction": recognition["display_prediction"],
                "display_prediction": recognition["display_prediction"],
                "confidence": recognition["confidence"],
                "prediction_ready": accepted_new_word,
                "english": english,
                "kannada": last_translation_kn if translated else "",
                "hindi": last_translation_hi if translated else "",
                "translation_pending": bool(english)
                and translated_sentence != english,
                "session": active_session_id,
                "recognition_sequence": current_sequence,
                "frame_id": requested_frame,
            }
        )


@app.route("/state")
def state():
    return jsonify(current_state())


@app.route("/clear")
def clear():
    global sentence
    global last_translation_kn
    global last_translation_hi
    global translated_sentence
    global last_scheduled_sentence
    global pending_language_text
    global language_job_id
    global session_id
    global recognition_sequence
    global latest_received_frame_id
    global last_hand_time

    with state_lock:
        session_id += 1
        recognition_sequence += 1
        language_job_id += 1
        sentence = []
        last_translation_kn = ""
        last_translation_hi = ""
        translated_sentence = ""
        last_scheduled_sentence = ""
        pending_language_text = ""
        latest_received_frame_id = 0
        last_hand_time = 0.0
        reset_prediction_tracking(reset_acceptance=True)
        new_session = session_id

    return jsonify({"status": "cleared", "session": new_session})


@app.route("/speech")
def speech():
    language = request.args.get("lang", "en")
    requested_text = request.args.get("text", "").strip()

    if requested_text and language in {"en", "kn", "hi"}:
        try:
            text_to_speech(requested_text, language, force=True)
        except Exception as error:
            print("Requested speech error:", error)

    filename = {
        "kn": "kannada.mp3",
        "hi": "hindi.mp3",
    }.get(language, "english.mp3")
    return send_file(BASE_DIR / filename, mimetype="audio/mpeg", max_age=0)


@app.route("/")
def home():
    return jsonify({"message": "ISL Translator Backend Running"})


if __name__ == "__main__":
    print("\nBackend Started")
    print("Open Frontend")
    print("Camera Ready\n")
    app.run(host="0.0.0.0", port=5000, threaded=True)
