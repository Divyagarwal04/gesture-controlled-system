import cv2
import mediapipe as mp
import numpy as np
import math

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(max_num_hands=2, min_detection_confidence=0.7)

cap = cv2.VideoCapture(0)

clone_mode = False
frozen_frame = None
seal_counter = 0

def finger_angle(hand):
    dx = hand.landmark[8].x - hand.landmark[6].x
    dy = hand.landmark[8].y - hand.landmark[6].y
    return abs(math.degrees(math.atan2(dy, dx)))

def tips_close(hand1, hand2):
    x1, y1 = hand1.landmark[8].x, hand1.landmark[8].y
    x2, y2 = hand2.landmark[8].x, hand2.landmark[8].y
    dist = math.hypot(x1 - x2, y1 - y2)
    return dist < 0.10

while True:
    success, frame = cap.read()
    if not success:
        break

    frame = cv2.flip(frame, 1)
    frame = cv2.resize(frame, (480, 360))
    h, w, _ = frame.shape

    if not clone_mode:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)

        if results.multi_hand_landmarks and len(results.multi_hand_landmarks) == 2:
            hand1 = results.multi_hand_landmarks[0]
            hand2 = results.multi_hand_landmarks[1]

            mp_draw.draw_landmarks(frame, hand1, mp_hands.HAND_CONNECTIONS)
            mp_draw.draw_landmarks(frame, hand2, mp_hands.HAND_CONNECTIONS)

            angle1 = finger_angle(hand1)
            angle2 = finger_angle(hand2)

            vertical1 = 60 < angle1 < 120
            horizontal1 = angle1 < 40 or angle1 > 140

            vertical2 = 60 < angle2 < 120
            horizontal2 = angle2 < 40 or angle2 > 140

            condition = (
                ((vertical1 and horizontal2) or (vertical2 and horizontal1))
                and tips_close(hand1, hand2)
            )

            if condition:
                seal_counter += 1
            else:
                seal_counter = 0

            if seal_counter > 5:
                clone_mode = True
                frozen_frame = frame.copy()
        else:
            seal_counter = 0

    if clone_mode and frozen_frame is not None:
        output = frozen_frame.copy()

        offsets = [-180, -120, -60, 60, 120, 180]

        for x_offset in offsets:
            M = np.float32([[1, 0, x_offset], [0, 1, 0]])
            shifted = cv2.warpAffine(frozen_frame, M, (w, h))

            gray = cv2.cvtColor(shifted, cv2.COLOR_BGR2GRAY)
            _, mask = cv2.threshold(gray, 1, 255, cv2.THRESH_BINARY)

            mask_inv = cv2.bitwise_not(mask)

            bg = cv2.bitwise_and(output, output, mask=mask_inv)
            fg = cv2.bitwise_and(shifted, shifted, mask=mask)

            output = cv2.add(bg, fg)

        cv2.imshow("Shadow Clone Jutsu", output)
    else:
        cv2.imshow("Shadow Clone Jutsu", frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord('q'):
        break
    if key == ord('r'):
        clone_mode = False
        frozen_frame = None
        seal_counter = 0

cap.release()
cv2.destroyAllWindows()