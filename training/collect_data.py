import cv2
import mediapipe as mp
import csv
import os
import time

# ------------------------------------------------
# MEDIAPIPE HANDS
# ------------------------------------------------

mp_hands = mp.solutions.hands

hands = mp_hands.Hands(
    static_image_mode=False,
    # Keep the landmark model explicit so collection and backend inference
    # always generate the same hand geometry.
    model_complexity=1,
    max_num_hands=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

mp_draw = mp.solutions.drawing_utils


# ------------------------------------------------
# ENTER SIGN NAME
# ------------------------------------------------

label = input(
    "Enter sign name (example: BREAKFAST): "
).strip().upper()

if not label:
    print("Invalid sign name.")
    exit()


# ------------------------------------------------
# DATASET FOLDER
# ------------------------------------------------

base_dir = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

dataset_folder = os.path.join(
    base_dir,
    "dataset"
)

os.makedirs(
    dataset_folder,
    exist_ok=True
)


file_path = os.path.join(
    dataset_folder,
    f"{label}.csv"
)

print("\nSaving data to:")
print(file_path)


# ------------------------------------------------
# CAMERA
# ------------------------------------------------

cap = cv2.VideoCapture(0)

if not cap.isOpened():

    print("ERROR: Camera could not be opened.")
    exit()


# Camera resolution
cap.set(
    cv2.CAP_PROP_FRAME_WIDTH,
    640
)

cap.set(
    cv2.CAP_PROP_FRAME_HEIGHT,
    480
)


# ------------------------------------------------
# SETTINGS
# ------------------------------------------------

TARGET_SAMPLES = 1000

data = []

last_capture_time = 0

CAPTURE_DELAY = 0.05


print("\n==========================================")
print(" SIGN DATA COLLECTION")
print("==========================================")
print("Sign :", label)
print("Target samples :", TARGET_SAMPLES)
print()
print("Show the sign clearly.")
print("Move your hand slightly while collecting.")
print("Press Q to stop.")
print("==========================================\n")


# ------------------------------------------------
# COLLECTION LOOP
# ------------------------------------------------

while len(data) < TARGET_SAMPLES:

    success, frame = cap.read()

    if not success:
        print("Unable to read camera.")
        break


    # Mirror camera
    frame = cv2.flip(
        frame,
        1
    )


    # Convert to RGB
    rgb = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )


    # MediaPipe
    results = hands.process(rgb)


    # ------------------------------------------------
    # HAND DETECTED
    # ------------------------------------------------

    if results.multi_hand_landmarks:

        hand_landmarks = results.multi_hand_landmarks[0]


        current_time = time.time()


        # Control capture speed
        if current_time - last_capture_time >= CAPTURE_DELAY:

            landmarks = []


            # 21 landmarks × 3 values = 63
            for point in hand_landmarks.landmark:

                landmarks.append(
                    point.x
                )

                landmarks.append(
                    point.y
                )

                landmarks.append(
                    point.z
                )


            # Add label
            landmarks.append(
                label
            )


            data.append(
                landmarks
            )


            last_capture_time = current_time


        # Draw landmarks
        mp_draw.draw_landmarks(
            frame,
            hand_landmarks,
            mp_hands.HAND_CONNECTIONS
        )


    # ------------------------------------------------
    # DISPLAY INFORMATION
    # ------------------------------------------------

    cv2.putText(
        frame,
        f"Sign: {label}",
        (10, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )


    cv2.putText(
        frame,
        f"Samples: {len(data)}/{TARGET_SAMPLES}",
        (10, 75),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2
    )


    cv2.putText(
        frame,
        "Press Q to stop",
        (10, 110),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 0, 255),
        2
    )


    cv2.imshow(
        "Collect Sign Data",
        frame
    )


    # ------------------------------------------------
    # STOP WITH Q
    # ------------------------------------------------

    if cv2.waitKey(1) & 0xFF == ord("q"):

        print("\nCollection stopped by user.")
        break


# ------------------------------------------------
# RELEASE CAMERA
# ------------------------------------------------

cap.release()

cv2.destroyAllWindows()


# ------------------------------------------------
# SAVE DATA
# ------------------------------------------------

if len(data) > 0:

    # Keep earlier recording sessions. Collecting the same sign from a new
    # position, distance, and lighting condition improves live accuracy.
    file_exists = os.path.exists(file_path) and os.path.getsize(file_path) > 0
    with open(
        file_path,
        "a",
        newline=""
    ) as file:

        writer = csv.writer(file)

        writer.writerows(data)


    print("\n==========================================")
    print(" RECORDING COMPLETED")
    print("==========================================")
    print("Sign :", label)
    print("Samples added :", len(data))
    print("Append mode   :", file_exists)
    print("Saved file :", file_path)
    print("==========================================")

else:

    print("\nNo samples were collected.")
    print("CSV file was not created.")


# ------------------------------------------------
# CLOSE MEDIAPIPE
# ------------------------------------------------

hands.close()
