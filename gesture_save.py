import cv2
import mediapipe as mp
import csv
import os
from datetime import datetime

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.5
)

LANDMARK_NAMES = [
    "WRIST",
    "THUMB_CMC", "THUMB_MCP", "THUMB_IP", "THUMB_TIP",
    "INDEX_MCP", "INDEX_PIP", "INDEX_DIP", "INDEX_TIP",
    "MIDDLE_MCP", "MIDDLE_PIP", "MIDDLE_DIP", "MIDDLE_TIP",
    "RING_MCP", "RING_PIP", "RING_DIP", "RING_TIP",
    "PINKY_MCP", "PINKY_PIP", "PINKY_DIP", "PINKY_TIP",
]

CSV_FILE = "gesture_definitions.csv"
CSV_HEADERS = ["gesture_name", "hand", "capture_id", "timestamp",
               "landmark_id", "landmark_name", "x", "y", "z"]

def init_csv():
    if not os.path.exists(CSV_FILE):
        with open(CSV_FILE, "w", newline="") as f:
            csv.writer(f).writerow(CSV_HEADERS)
        print(f"[+] Created new file: {CSV_FILE}")
    else:
        print(f"[+] Appending to existing file: {CSV_FILE}")

def save_to_csv(gesture_name, hand_label, capture_id, landmarks):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(CSV_FILE, "a", newline="") as f:
        writer = csv.writer(f)
        for i, lm in enumerate(landmarks):
            writer.writerow([
                gesture_name, hand_label, capture_id, timestamp,
                i, LANDMARK_NAMES[i],
                round(lm.x, 4), round(lm.y, 4), round(lm.z, 4),
            ])

def draw_text_with_bg(frame, text, pos, font_scale=0.65, thickness=1,
                      text_color=(255, 255, 255), bg_color=(0, 0, 0)):
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    x, y = pos
    cv2.rectangle(frame, (x - 4, y - th - 6), (x + tw + 4, y + baseline), bg_color, -1)
    cv2.putText(frame, text, (x, y), font, font_scale, text_color, thickness, cv2.LINE_AA)

def draw_input_box(frame, typing_buffer, frame_w):
    """Draw the on-screen typing prompt at the bottom of the frame."""
    h = frame.shape[0]
    box_y1, box_y2 = h - 60, h - 10

    # Semi-transparent dark background
    overlay = frame.copy()
    cv2.rectangle(overlay, (10, box_y1), (frame_w - 10, box_y2), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

    cv2.rectangle(frame, (10, box_y1), (frame_w - 10, box_y2), (100, 255, 100), 2)

    prompt = "Gesture name: "
    cursor = "_" if (datetime.now().microsecond // 300000) % 2 == 0 else " "
    display = prompt + typing_buffer + cursor

    cv2.putText(frame, display, (20, box_y2 - 16),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (100, 255, 100), 2, cv2.LINE_AA)
    cv2.putText(frame, "ENTER=confirm   ESC=cancel", (20, box_y1 + 14),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (160, 160, 160), 1, cv2.LINE_AA)

def draw_flash(frame, message, color=(100, 255, 100)):
    """Briefly overlay a centred confirmation message."""
    h, w = frame.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale, thickness = 1.0, 2
    (tw, th), _ = cv2.getTextSize(message, font, scale, thickness)
    x = (w - tw) // 2
    y = h // 2
    cv2.rectangle(frame, (x - 12, y - th - 12), (x + tw + 12, y + 12), (0, 0, 0), -1)
    cv2.putText(frame, message, (x, y), font, scale, color, thickness, cv2.LINE_AA)

# ── State ─────────────────────────────────────────────────────────────────────
cap = cv2.VideoCapture(4, cv2.CAP_DSHOW)
if not cap.isOpened():
    print("Webcam not detected")
    exit()

init_csv()

capture_count  = 0
pending_gesture = None   # confirmed gesture name
typing_mode    = False   # True while user is typing a name
typing_buffer  = ""      # characters typed so far
flash_msg      = ""      # brief on-screen confirmation text
flash_timer    = 0       # frames remaining to show flash

print("\n[+] Window controls:")
print("    G     = start typing gesture name (in the video window)")
print("    ENTER = confirm name")
print("    ESC   = cancel typing")
print("    SPACE = capture current landmarks")
print("    Q     = quit\n")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    h, w = frame.shape[:2]
    num_hands = 0

    # ── Draw hand skeletons ───────────────────────────────────────────────────
    if result.multi_hand_landmarks and result.multi_handedness:
        num_hands = len(result.multi_hand_landmarks)
        for hand_landmarks, handedness in zip(result.multi_hand_landmarks,
                                               result.multi_handedness):
            label = handedness.classification[0].label
            color = (255, 180, 60) if label == "Left" else (60, 200, 255)

            mp_drawing.draw_landmarks(
                frame, hand_landmarks, mp_hands.HAND_CONNECTIONS,
                mp_drawing.DrawingSpec(color=color, thickness=2, circle_radius=4),
                mp_drawing.DrawingSpec(color=color, thickness=2)
            )

            wx = int(hand_landmarks.landmark[0].x * w)
            wy = int(hand_landmarks.landmark[0].y * h)
            draw_text_with_bg(frame, label, (wx - 20, wy + 30),
                              text_color=color, bg_color=(0, 0, 0))

    # ── Top HUD ───────────────────────────────────────────────────────────────
    if pending_gesture:
        gesture_display = f"Gesture: [{pending_gesture}]"
        g_color = (100, 255, 100)
    else:
        gesture_display = "Gesture: [none  —  press G to set]"
        g_color = (160, 160, 160)

    draw_text_with_bg(frame, gesture_display, (10, 30),
                      font_scale=0.7, thickness=2,
                      text_color=g_color, bg_color=(0, 0, 0))

    status = (f"Hands: {num_hands}   Captures: {capture_count}   "
              f"{'[TYPING]  ' if typing_mode else ''}G=name  SPACE=save  Q=quit")
    draw_text_with_bg(frame, status, (10, 62),
                      font_scale=0.48, thickness=1,
                      text_color=(200, 200, 200), bg_color=(0, 0, 0))

    # ── Typing overlay ────────────────────────────────────────────────────────
    if typing_mode:
        draw_input_box(frame, typing_buffer, w)

    # ── Flash message ─────────────────────────────────────────────────────────
    if flash_timer > 0:
        draw_flash(frame, flash_msg)
        flash_timer -= 1

    cv2.imshow("Gesture Calibration", frame)

    # ── Key handling ──────────────────────────────────────────────────────────
    key = cv2.waitKey(1) & 0xFF

    if typing_mode:
        if key == 13:   # Enter — confirm
            name = typing_buffer.strip().lower().replace(" ", "_")
            if name:
                pending_gesture = name
                flash_msg   = f"Gesture set: {pending_gesture}"
                flash_timer = 45
                print(f"  [>] Gesture name set to '{pending_gesture}'")
            typing_mode   = False
            typing_buffer = ""

        elif key == 27:   # Escape — cancel
            typing_mode   = False
            typing_buffer = ""

        elif key == 8:    # Backspace
            typing_buffer = typing_buffer[:-1]

        elif 32 <= key <= 126:   # Printable ASCII
            typing_buffer += chr(key)

    else:
        if key == ord('q'):
            break

        elif key == ord('g'):
            typing_mode   = True
            typing_buffer = ""

        elif key == ord(' '):
            if not pending_gesture:
                flash_msg   = "Set a gesture name first  (press G)"
                flash_timer = 50
            elif not result.multi_hand_landmarks:
                flash_msg   = "No hands detected!"
                flash_timer = 50
            else:
                capture_count += 1
                ts = datetime.now().strftime("%H:%M:%S")
                saved_hands = []
                for hand_landmarks, handedness in zip(result.multi_hand_landmarks,
                                                       result.multi_handedness):
                    label = handedness.classification[0].label
                    conf  = handedness.classification[0].score
                    save_to_csv(pending_gesture, label, capture_count,
                                hand_landmarks.landmark)
                    saved_hands.append(f"{label}({conf:.0%})")
                    print(f"  [{ts}] #{capture_count}  {pending_gesture}  |  "
                          f"{label} hand  {conf:.1%}")

                flash_msg   = f"Saved #{capture_count}  {pending_gesture}  [{', '.join(saved_hands)}]"
                flash_timer = 55

print(f"\n[+] Done. Captures: {capture_count}  →  {CSV_FILE}\n")
cap.release()
cv2.destroyAllWindows()