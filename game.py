import cv2
import mediapipe as mp
import pyautogui

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,   # allow detecting both hands
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

print("Gesture Controller Ready.")
print("✊ Closed Fist = Accelerate (RIGHT key)")
print("✋ Open Palm = Brake (LEFT key)")
print("✌ Peace (Right Hand) = Press ENTER")
print("Press 'q' to quit.")

accelerating = False
braking = False
entering = False

while cap.isOpened():
    success, image = cap.read()
    if not success:
        continue

    image = cv2.flip(image, 1)
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    results = hands.process(image_rgb)

    current_fist = False
    current_palm = False
    current_peace = False

    if results.multi_hand_landmarks:
        for hand_landmarks, handedness in zip(results.multi_hand_landmarks, results.multi_handedness):
            hand_label = handedness.classification[0].label  # "Left" or "Right"
            mp_draw.draw_landmarks(image, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            def y(id): return hand_landmarks.landmark[id].y
            def x(id): return hand_landmarks.landmark[id].x

            # Count extended fingers
            fingers_up = {
                "index": y(mp_hands.HandLandmark.INDEX_FINGER_TIP) < y(mp_hands.HandLandmark.INDEX_FINGER_PIP),
                "middle": y(mp_hands.HandLandmark.MIDDLE_FINGER_TIP) < y(mp_hands.HandLandmark.MIDDLE_FINGER_PIP),
                "ring": y(mp_hands.HandLandmark.RING_FINGER_TIP) < y(mp_hands.HandLandmark.RING_FINGER_PIP),
                "pinky": y(mp_hands.HandLandmark.PINKY_TIP) < y(mp_hands.HandLandmark.PINKY_PIP),
                "thumb": x(mp_hands.HandLandmark.THUMB_TIP) < x(mp_hands.HandLandmark.THUMB_IP)
            }
            total_up = sum(fingers_up.values())

            # Fist (all fingers down or ≤1)
            if total_up <= 1:
                current_fist = True

            # Palm (4 or more extended)
            elif total_up >= 4:
                current_palm = True

            # Peace sign (index & middle up, others down) with RIGHT hand
            if hand_label == "Right":
                if fingers_up["index"] and fingers_up["middle"] and not fingers_up["ring"] and not fingers_up["pinky"]:
                    current_peace = True

    # --- Accelerator Control (Fist) ---
    if current_fist and not accelerating:
        pyautogui.keyDown("right")
        accelerating = True
        print("➡ Accelerating (Fist)")
    if not current_fist and accelerating:
        pyautogui.keyUp("right")
        accelerating = False
        print("🛑 Stop Accelerating")

    # --- Brake Control (Palm) ---
    if current_palm and not braking:
        pyautogui.keyDown("left")
        braking = True
        print("⬅ Braking (Palm)")
    if not current_palm and braking:
        pyautogui.keyUp("left")
        braking = False
        print("🛑 Stop Braking")

    # --- Enter Control (Peace sign) ---
    if current_peace and not entering:
        pyautogui.press("enter")
        entering = True
        print("↩ ENTER (Peace sign)")
    if not current_peace:
        entering = False

    # HUD overlay
    status_text = ""
    if accelerating: status_text += "Accelerating (➡) "
    if braking: status_text += "Braking (⬅) "
    if current_peace: status_text += "ENTER (↩) "
    cv2.putText(image, status_text, (10, 40), cv2.FONT_HERSHEY_SIMPLEX,
                1, (0, 255, 0), 3, cv2.LINE_AA)

    cv2.imshow("Hand Gesture Controller", image)
    if cv2.waitKey(5) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
