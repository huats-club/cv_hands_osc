import cv2
import mediapipe as mp
import csv
import numpy as np
from collections import defaultdict

CSV_FILE = "gesture_definitions.csv"

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.5
)

# ── 1. Load & process gesture definitions ────────────────────────────────────

def normalize_landmarks(landmarks_21):
    """
    Translate so wrist (point 0) is at origin, then scale so the
    longest distance from wrist to any other point = 1.0.
    This removes position and hand-size variation.
    landmarks_21: np.array shape (21, 3)
    """
    lm = landmarks_21.copy()
    lm -= lm[0]                          # translate: wrist → origin
    scale = np.max(np.linalg.norm(lm, axis=1))
    if scale > 0:
        lm /= scale                      # scale: largest reach → 1.0
    return lm

def load_gesture_definitions(csv_file):
    """
    Returns a dict:
      {
        (gesture_name, hand_label): np.array shape (21, 3)   ← averaged template
      }
    """
    # Group rows by (gesture_name, hand, capture_id)
    raw = defaultdict(lambda: np.zeros((21, 3)))
    counts = defaultdict(int)

    with open(csv_file, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            key = (row["gesture_name"], row["hand"], row["capture_id"])
            lm_id = int(row["landmark_id"])
            raw[key][lm_id] = [float(row["x"]), float(row["y"]), float(row["z"])]
            if lm_id == 20:
                counts[key] += 1   # mark capture complete

    # Normalize each capture, then average per (gesture, hand)
    gesture_sums  = defaultdict(lambda: np.zeros((21, 3)))
    gesture_count = defaultdict(int)

    for (gesture, hand, _cap_id), lm_array in raw.items():
        normed = normalize_landmarks(lm_array)
        gesture_sums[(gesture, hand)]  += normed
        gesture_count[(gesture, hand)] += 1

    templates = {}
    for key, total in gesture_sums.items():
        templates[key] = total / gesture_count[key]

    print(f"[+] Loaded {len(templates)} gesture templates:")
    for (gesture, hand), _ in templates.items():
        n = gesture_count[(gesture, hand)]
        print(f"    {gesture:<20} {hand}  ({n} capture{'s' if n>1 else ''})")

    return templates

# ── 2. Match incoming frame landmarks against templates ───────────────────────

def match_gesture(landmarks_21_raw, hand_label, templates, threshold=0.35):
    """
    Normalize the live landmarks and find the closest template.
    Returns (gesture_name, distance) or (None, distance) if above threshold.
    threshold: max average per-point distance to accept a match (tune this)
    """
    live = normalize_landmarks(landmarks_21_raw)

    best_gesture  = None
    best_distance = float("inf")

    for (gesture, hand), template in templates.items():
        if hand != hand_label:
            continue
        # Mean Euclidean distance across all 21 points
        dist = np.mean(np.linalg.norm(live - template, axis=1))
        if dist < best_distance:
            best_distance = dist
            best_gesture  = gesture

    if best_distance > threshold:
        return None, best_distance     # too far from any known gesture
    return best_gesture, best_distance

# ── 3. Helpers ────────────────────────────────────────────────────────────────

def draw_text_with_bg(frame, text, pos, font_scale=0.7, thickness=2,
                       text_color=(255, 255, 255), bg_color=(0, 0, 0)):
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    x, y = pos
    cv2.rectangle(frame, (x - 4, y - th - 6), (x + tw + 4, y + baseline),
                  bg_color, -1)
    cv2.putText(frame, text, (x, y), font, font_scale,
                text_color, thickness, cv2.LINE_AA)

HAND_COLORS = {
    "Left":  (255, 180,  60),
    "Right": ( 60, 200, 255),
}

# ── 4. Main loop ──────────────────────────────────────────────────────────────

templates = load_gesture_definitions(CSV_FILE)

cap = cv2.VideoCapture(4, cv2.CAP_DSHOW)
if not cap.isOpened():
    print("Webcam not detected")
    exit()

print("\n[+] Running — press Q to quit\n")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    hud_lines = []   # stacked top-left labels

    if result.multi_hand_landmarks and result.multi_handedness:
        for idx, (hand_landmarks, handedness) in enumerate(
                zip(result.multi_hand_landmarks, result.multi_handedness)):

            label = handedness.classification[0].label
            conf  = handedness.classification[0].score
            color = HAND_COLORS.get(label, (200, 200, 200))
            bg    = tuple(int(c * 0.3) for c in color)

            # Draw skeleton
            mp_drawing.draw_landmarks(
                frame, hand_landmarks, mp_hands.HAND_CONNECTIONS,
                mp_drawing.DrawingSpec(color=color, thickness=2, circle_radius=4),
                mp_drawing.DrawingSpec(color=color, thickness=2)
            )

            # Build (21, 3) array from live landmarks
            lm_array = np.array([[lm.x, lm.y, lm.z]
                                  for lm in hand_landmarks.landmark])

            gesture, distance = match_gesture(lm_array, label, templates)

            # Wrist label
            h, w, _ = frame.shape
            wx = int(hand_landmarks.landmark[0].x * w)
            wy = int(hand_landmarks.landmark[0].y * h)
            wrist_text = f"{label} ({conf:.0%})"
            draw_text_with_bg(frame, wrist_text, (wx - 20, wy + 35),
                              font_scale=0.55, thickness=1,
                              text_color=color, bg_color=bg)

            # Gesture result for HUD
            if gesture:
                gesture_text = f"{label}: {gesture}  [{distance:.3f}]"
            else:
                gesture_text = f"{label}: unknown  [{distance:.3f}]"

            hud_lines.append((gesture_text, color, bg))

    # Draw stacked HUD top-left
    if hud_lines:
        for i, (text, color, bg) in enumerate(hud_lines):
            draw_text_with_bg(frame, text, (10, 38 + i * 44),
                              font_scale=0.75, thickness=2,
                              text_color=color, bg_color=bg)
    else:
        draw_text_with_bg(frame, "No hands detected", (10, 38),
                          font_scale=0.65, bg_color=(40, 40, 40),
                          text_color=(160, 160, 160))

    cv2.imshow("Gesture Recognition", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()