import cv2
import mediapipe as mp
import csv
import numpy as np
import time
from collections import defaultdict
from pythonosc import udp_client

# ── OSC Configuration — edit these to match your receiver ────────────────────
OSC_IP      = "127.0.0.1"   # IP of the receiving device
OSC_PORT    = 8888              # Port of the receiving device
OSC_ADDRESS = "/gesture"        # OSC address
# ─────────────────────────────────────────────────────────────────────────────

# ── Debounce Configuration ────────────────────────────────────────────────────
CONFIRM_FRAMES = 8      
OSC_COOLDOWN   = 0.5    
# ─────────────────────────────────────────────────────────────────────────────

CSV_FILE = "gesture_definitions.csv"

mp_hands   = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.5
)

# ── OSC client ────────────────────────────────────────────────────────────────

def create_osc_client(ip, port):
    try:
        client = udp_client.SimpleUDPClient(ip, port)
        print(f"[+] OSC client ready  ->  {ip}:{port}")
        return client
    except Exception as e:
        print(f"[!] OSC client failed: {e}")
        return None

def send_osc(client, address, message):
    if client is None:
        return
    try:
        client.send_message(address, message)
        print(f"    OSC  {address}  ->  {message}")
    except Exception as e:
        print(f"    OSC error: {e}")

# ── 1. Load & process gesture definitions ────────────────────────────────────

def normalize_landmarks(landmarks_21):
    lm = landmarks_21.copy()
    lm -= lm[0]
    scale = np.max(np.linalg.norm(lm, axis=1))
    if scale > 0:
        lm /= scale
    return lm

def load_gesture_definitions(csv_file):
    raw    = defaultdict(lambda: np.zeros((21, 3)))
    counts = defaultdict(int)

    with open(csv_file, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            key   = (row["gesture_name"], row["hand"], row["capture_id"])
            lm_id = int(row["landmark_id"])
            raw[key][lm_id] = [float(row["x"]), float(row["y"]), float(row["z"])]
            if lm_id == 20:
                counts[key] += 1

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

# ── 2. Match gesture ──────────────────────────────────────────────────────────

def match_gesture(landmarks_21_raw, hand_label, templates, threshold=0.35):
    live = normalize_landmarks(landmarks_21_raw)

    best_gesture  = None
    best_distance = float("inf")

    for (gesture, hand), template in templates.items():
        if hand != hand_label:
            continue
        dist = np.mean(np.linalg.norm(live - template, axis=1))
        if dist < best_distance:
            best_distance = dist
            best_gesture  = gesture

    if best_distance > threshold:
        return None, best_distance
    return best_gesture, best_distance

# ── 3. Debounce logic ─────────────────────────────────────────────────────────

def update_debounce(hand_label, raw_gesture, osc_client):
    """
    Feed the raw per-frame gesture into the debounce state machine.

    Sends OSC only when ALL three conditions are met:
      1. The same gesture has appeared for CONFIRM_FRAMES consecutive frames
      2. It differs from the last confirmed (already-sent) gesture
      3. OSC_COOLDOWN seconds have passed since the last send on this hand

    Returns the current confirmed gesture for display.
    """
    db  = debounce[hand_label]
    now = time.time()

    # Update candidate streak
    if raw_gesture == db["candidate"]:
        db["candidate_count"] += 1
    else:
        db["candidate"]       = raw_gesture
        db["candidate_count"] = 1

    # Promote candidate to confirmed if it has held long enough
    if db["candidate_count"] >= CONFIRM_FRAMES:
        candidate = db["candidate"]

        if (candidate is not None
                and candidate != db["confirmed"]
                and (now - db["last_sent_time"]) >= OSC_COOLDOWN):

            db["confirmed"]      = candidate
            db["last_sent_time"] = now
            send_osc(osc_client, OSC_ADDRESS, candidate)

    return db["confirmed"]

# ── 4. Draw helper ────────────────────────────────────────────────────────────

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

# ── 5. Init ───────────────────────────────────────────────────────────────────

templates  = load_gesture_definitions(CSV_FILE)
osc_client = create_osc_client(OSC_IP, OSC_PORT)

# Debounce state per hand
#   candidate       : gesture currently being evaluated (not yet confirmed)
#   candidate_count : how many consecutive frames it has held
#   confirmed       : last gesture that passed threshold and was sent via OSC
#   last_sent_time  : timestamp of last OSC send (for cooldown)
debounce = {
    "Left":  {"candidate": None, "candidate_count": 0,
              "confirmed": None, "last_sent_time": 0.0},
    "Right": {"candidate": None, "candidate_count": 0,
              "confirmed": None, "last_sent_time": 0.0},
}

cap = cv2.VideoCapture(4, cv2.CAP_DSHOW)
if not cap.isOpened():
    print("Webcam not detected")
    exit()

print(f"\n[+] Debounce: confirm={CONFIRM_FRAMES} frames  |  cooldown={OSC_COOLDOWN}s")
print("[+] Running — press Q to quit\n")

# ── 6. Main loop ──────────────────────────────────────────────────────────────

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame  = cv2.flip(frame, 1)
    rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    hud_lines      = []
    detected_hands = set()

    if result.multi_hand_landmarks and result.multi_handedness:
        for hand_landmarks, handedness in zip(result.multi_hand_landmarks,
                                               result.multi_handedness):

            label = handedness.classification[0].label
            conf  = handedness.classification[0].score
            color = HAND_COLORS.get(label, (200, 200, 200))
            bg    = tuple(int(c * 0.3) for c in color)

            detected_hands.add(label)

            mp_drawing.draw_landmarks(
                frame, hand_landmarks, mp_hands.HAND_CONNECTIONS,
                mp_drawing.DrawingSpec(color=color, thickness=2, circle_radius=4),
                mp_drawing.DrawingSpec(color=color, thickness=2)
            )

            lm_array = np.array([[lm.x, lm.y, lm.z]
                                  for lm in hand_landmarks.landmark])

            raw_gesture, distance = match_gesture(lm_array, label, templates)

            # Run debounce — sends OSC if conditions are met
            confirmed_gesture = update_debounce(label, raw_gesture, osc_client)

            # Wrist label
            h, w, _ = frame.shape
            wx = int(hand_landmarks.landmark[0].x * w)
            wy = int(hand_landmarks.landmark[0].y * h)
            draw_text_with_bg(frame, f"{label} ({conf:.0%})",
                              (wx - 20, wy + 35),
                              font_scale=0.55, thickness=1,
                              text_color=color, bg_color=bg)

            # Progress bar showing how close candidate is to confirmation
            db          = debounce[label]
            bar_filled  = min(db["candidate_count"], CONFIRM_FRAMES)
            bar         = "#" * bar_filled + "-" * (CONFIRM_FRAMES - bar_filled)

            if raw_gesture:
                raw_text = f"{label}: {raw_gesture}  d={distance:.3f}  [{bar}]"
            else:
                raw_text = f"{label}: unknown  d={distance:.3f}"
            hud_lines.append((raw_text, color, bg))

            if confirmed_gesture:
                hud_lines.append((f"  -> sent: {confirmed_gesture}",
                                  color, (20, 20, 20)))

    # Reset debounce for hands that disappeared from frame
    for hand in ("Left", "Right"):
        if hand not in detected_hands:
            debounce[hand]["candidate"]       = None
            debounce[hand]["candidate_count"] = 0
            debounce[hand]["confirmed"]       = None

    # Draw stacked HUD
    if hud_lines:
        for i, (text, color, bg) in enumerate(hud_lines):
            draw_text_with_bg(frame, text, (10, 38 + i * 38),
                              font_scale=0.62, thickness=2,
                              text_color=color, bg_color=bg)
    else:
        draw_text_with_bg(frame, "No hands detected", (10, 38),
                          font_scale=0.65, bg_color=(40, 40, 40),
                          text_color=(160, 160, 160))

    # Status bar bottom
    status = (f"OSC {OSC_IP}:{OSC_PORT}  |  "
              f"confirm={CONFIRM_FRAMES}f  cooldown={OSC_COOLDOWN}s")
    draw_text_with_bg(frame, status, (10, frame.shape[0] - 15),
                      font_scale=0.42, thickness=1,
                      text_color=(180, 180, 180), bg_color=(30, 30, 30))

    cv2.imshow("Gesture Recognition", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()