import cv2
import mediapipe as mp
import time


# ----------------------------
# MediaPipe Setup
# ----------------------------

mp_hands = mp.solutions.hands

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    model_complexity=0,
    min_detection_confidence=0.3,
    min_tracking_confidence=0.3
)


mp_draw = mp.solutions.drawing_utils



# ----------------------------
# Camera
# ----------------------------

cap = cv2.VideoCapture(0)


if not cap.isOpened():
    print("Camera not opened")
    exit()



previous_time = 0



# ----------------------------
# Detection Loop
# ----------------------------

while True:


    success, frame = cap.read()


    if not success:
        print("Cannot read camera")
        break



    # Mirror camera

    frame = cv2.flip(
        frame,
        1
    )



    rgb = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )



    result = hands.process(
        rgb
    )



    if result.multi_hand_landmarks:


        print("Hand detected")


        for hand_landmarks in result.multi_hand_landmarks:


            mp_draw.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )


    else:

        print("No hand")



    # FPS

    current_time = time.time()

    fps = 1 / (
        current_time - previous_time
    )

    previous_time = current_time



    cv2.putText(
        frame,
        "FPS: " + str(int(fps)),
        (10,40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0,255,0),
        2
    )



    cv2.imshow(
        "Hand Detection",
        frame
    )



    key = cv2.waitKey(1)


    if key == ord('q'):
        break



# ----------------------------
# Release
# ----------------------------

cap.release()

cv2.destroyAllWindows()