import cv2
import mediapipe as mp
import pyautogui
import math
import time
import numpy as np
import screen_brightness_control as sbc

# ---------------- INITIALIZATION ---------------- #

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1)
mp_draw = mp.solutions.drawing_utils

screen_width, screen_height = pyautogui.size()
camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print("Camera not detected")
    exit()

smoothening = 6
prev_x, prev_y = 0, 0
dragging = False
prev_time = 0
last_brightness = 50

# ---------------- MAIN LOOP ---------------- #

while True:
    success, frame = camera.read()
    if not success:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    mode = "None"

    if results.multi_hand_landmarks:
        for hand in results.multi_hand_landmarks:

            mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)
            lm = hand.landmark

            index_tip = lm[8]
            thumb_tip = lm[4]
            middle_tip = lm[12]

            x1, y1 = int(index_tip.x * w), int(index_tip.y * h)
            x2, y2 = int(thumb_tip.x * w), int(thumb_tip.y * h)
            x3, y3 = int(middle_tip.x * w), int(middle_tip.y * h)

            cv2.circle(frame, (x1, y1), 8, (0, 255, 255), -1)
            cv2.circle(frame, (x2, y2), 8, (0, 255, 255), -1)

            distance = math.hypot(x2 - x1, y2 - y1)

            # ---------------- MOVE ---------------- #
            if index_tip.y < lm[6].y and middle_tip.y > lm[10].y:
                mode = "MOVE"

                screen_x = screen_width * index_tip.x
                screen_y = screen_height * index_tip.y

                curr_x = prev_x + (screen_x - prev_x) / smoothening
                curr_y = prev_y + (screen_y - prev_y) / smoothening

                pyautogui.moveTo(curr_x, curr_y)
                prev_x, prev_y = curr_x, curr_y

            # ---------------- DRAG ---------------- #
            if distance < 30:
                mode = "DRAG"
                if not dragging:
                    pyautogui.mouseDown()
                    dragging = True
            else:
                if dragging:
                    pyautogui.mouseUp()
                    dragging = False

            # ---------------- SCROLL ---------------- #
            if index_tip.y < lm[6].y and middle_tip.y < lm[10].y:
                mode = "SCROLL"
                if y3 < y1:
                    pyautogui.scroll(40)
                else:
                    pyautogui.scroll(-40)

            # ---------------- VOLUME (SYSTEM KEYS) ---------------- #
            if thumb_tip.y < lm[3].y and index_tip.y < lm[7].y and middle_tip.y < lm[11].y:
                mode = "VOLUME"

                if distance > 120:
                    pyautogui.press("volumeup")
                elif distance < 40:
                    pyautogui.press("volumedown")

            # ---------------- BRIGHTNESS ---------------- #
            if thumb_tip.y > lm[3].y and index_tip.y > lm[7].y:
                mode = "BRIGHTNESS"
                bright = int(np.interp(distance, [20, 200], [0, 100]))

                if abs(bright - last_brightness) > 5:
                    sbc.set_brightness(bright)
                    last_brightness = bright

    # ---------------- FPS ---------------- #
    curr_time = time.time()
    fps = 1 / (curr_time - prev_time) if prev_time != 0 else 0
    prev_time = curr_time

    cv2.putText(frame, f'Mode: {mode}', (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.putText(frame, f'FPS: {int(fps)}', (10, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)

    cv2.imshow("AI Virtual Mouse", frame)

    if cv2.waitKey(1) == 27:
        break

camera.release()
cv2.destroyAllWindows()