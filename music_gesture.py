"""
Gesture Music Maker — Chord Pad
--------------------------------
Left wheel  : root note  (C D E F G A B C — full octave, 8 wedges)
Right wheel : chord quality  (maj, m, 7, maj7, m7, sus4, dim — 7 wedges)

To play a chord: point LEFT index finger at a root + RIGHT index finger
at a quality. Both fingers must be on their wheels.

  Open palm  → sustain
  Fist       → mute
  Finger off → release

The HUD shows the chord's note components (e.g. "C major: C E G").

Songs you can play with this chord set (key of C major):
    Can't Help Falling in Love (simplified):  C  Em  Am  F  G
    Let It Be:                                C  G   Am  F
    Stand By Me:                              C  Am  F   G

Controls:
    Q       quit
    F       toggle fullscreen
    [ / ]   octave down / up
    , / .   master volume down / up
"""

import cv2
import mediapipe as mp
import numpy as np
import csv
import time
from collections import defaultdict

import pygame
import pygame.sndarray

# ── Config ────────────────────────────────────────────────────────────────────

CSV_FILE   = "gesture_definitions.csv"
CAM_INDEX  = 4
WINDOW_NAME = "Gesture Music — Chord Pad"
START_FULLSCREEN = True

GESTURE_THRESH = 0.40
SAMPLE_RATE    = 44100
LOOP_SEC       = 4.0

# Left wheel: 8 root notes — full octave from C up to high C
NOTE_NAMES     = ["C", "D", "E", "F", "G", "A", "B", "C"]
NOTE_SEMITONES = [0,    2,    4,    5,    7,    9,    11,   12]
N_ROOT_WEDGES  = 8

CHORD_QUALITIES = [
    ("maj",   [0, 4, 7]),
    ("m",     [0, 3, 7]),
    ("7",     [0, 4, 7, 10]),
    ("maj7",  [0, 4, 7, 11]),
    ("m7",    [0, 3, 7, 10]),
    ("sus4",  [0, 5, 7]),
    ("dim",   [0, 3, 6]),
]
QUALITY_NAMES = [q[0] for q in CHORD_QUALITIES]
QUALITY_FULL_NAMES = {
    "maj": "major", "m": "minor", "7": "dom7",
    "maj7": "maj7", "m7": "min7", "sus4": "sus4", "dim": "dim",
}
N_QUALITY_WEDGES = 7

# Chord voicing — root two octaves below C4, others one octave below.
# Puts chords in the C2..C4 range, where chord pads naturally sit.
CHORD_VOICING_OFFSETS = {
    3: [-24, -12, -12],
    4: [-24, -12, -12, -12],
}

BASE_FREQ = 261.63   # C4

def freq_for_semitone(semis_above_c4):
    return BASE_FREQ * (2 ** (semis_above_c4 / 12.0))

ATTACK_RATE  = 4.5
RELEASE_RATE = 3.0
MUTE_RATE    = 8.0

MASTER_VOLUME = 0.32

# ── Wheel geometry — adjustable for your screen / hand reach ────────────────
# Tweak these two if your setup changes:
WHEEL_RADIUS_FRAC     = 0.30      # wheel size as fraction of min(frame_w, frame_h)
WHEEL_SEPARATION_FRAC = 0.45      # horizontal distance between wheel CENTRES,
                                  # as fraction of frame width. Smaller = wheels
                                  # closer together (hands stay nearer centre of
                                  # frame, less likely to leave camera view).

# Less commonly tweaked:
WHEEL_DEADZONE_FRAC = 0.28        # inner dead-zone as fraction of wheel radius
WHEEL_Y_FRAC        = 0.50        # vertical centre — 0.50 = centred vertically
WEDGE_GAP_FRAC      = 0.25        # angular gap between wedges
HYSTERESIS_RAD      = np.deg2rad(4.0)

# How long the HUD stays visible after a change (seconds)
HUD_DISPLAY_SEC = 2.0

# ── Audio ─────────────────────────────────────────────────────────────────────

pygame.mixer.pre_init(frequency=SAMPLE_RATE, size=-16, channels=2, buffer=512)
pygame.init()
pygame.mixer.set_num_channels(32)


def make_loop_tone(freq, role="bass", duration=LOOP_SEC, pan=0.0):
    n = int(duration * SAMPLE_RATE)
    t = np.linspace(0, duration, n, endpoint=False)

    cents = np.random.uniform(-5, 5)
    freq *= 2 ** (cents / 1200)

    if role == "bass":
        wave = (np.sin(2 * np.pi * freq * t)
                + 0.20 * np.sin(2 * np.pi * 2 * freq * t))
    elif role == "high":
        wave = (np.sin(2 * np.pi * freq * t)
                + 0.15 * np.sin(2 * np.pi * 2 * freq * t)
                + 0.05 * np.sin(2 * np.pi * 3 * freq * t))
    else:
        wave = (np.sin(2 * np.pi * freq * t)
                + 0.18 * np.sin(2 * np.pi * 2 * freq * t)
                + 0.04 * np.sin(2 * np.pi * 3 * freq * t))

    tremolo = 1.0 + 0.04 * np.sin(2 * np.pi * 4.5 * t)
    wave *= tremolo
    wave /= np.max(np.abs(wave))

    pan = np.clip(pan, -1.0, 1.0)
    left_gain  = np.cos((pan + 1) * np.pi / 4)
    right_gain = np.sin((pan + 1) * np.pi / 4)

    audio_l = (wave * left_gain  * 32767 * 0.85).astype(np.int16)
    audio_r = (wave * right_gain * 32767 * 0.85).astype(np.int16)
    stereo = np.column_stack((audio_l, audio_r))
    return pygame.sndarray.make_sound(stereo)


def role_for_offset(offset_idx, total):
    if offset_idx == 0:
        return "bass"
    if offset_idx == total - 1:
        return "high"
    return "mid"


def pan_for_offset(offset_idx, total):
    if total == 1:
        return 0.0
    return -0.4 + 0.8 * (offset_idx / (total - 1))


def build_chord_sounds(octave_shift=0):
    """Build one Sound per (root, quality, voice_position)."""
    sounds = {}
    for root_idx, root_semi in enumerate(NOTE_SEMITONES):
        for q_idx, (q_name, intervals) in enumerate(CHORD_QUALITIES):
            voicing = CHORD_VOICING_OFFSETS[len(intervals)]
            n_voices = len(voicing)
            for pos, (interval, octave_offset) in enumerate(zip(intervals, voicing)):
                semis = root_semi + interval + octave_offset + 12 * octave_shift
                role = role_for_offset(pos, n_voices)
                pan  = pan_for_offset(pos, n_voices)
                sounds[(root_idx, q_idx, pos)] = make_loop_tone(
                    freq_for_semitone(semis), role=role, pan=pan
                )
    return sounds


class ChordVoice:
    def __init__(self):
        self.sound = None
        self.channel = None
        self.current_vol = 0.0
        self.target_vol  = 0.0

    def attach(self, sound):
        was_playing = self.channel is not None and self.channel.get_busy()
        vol = self.current_vol
        if self.channel:
            self.channel.stop()
            self.channel = None
        self.sound = sound
        if was_playing and vol > 0.001:
            self.channel = self.sound.play(loops=-1)
            self.channel.set_volume(vol, vol)

    def set_target(self, target):
        self.target_vol = max(0.0, min(1.0, target))

    def update(self, dt, master):
        diff = self.target_vol - self.current_vol
        if diff > 0:
            rate = ATTACK_RATE
        elif self.target_vol < 0.05 and self.current_vol > 0.3:
            rate = MUTE_RATE
        else:
            rate = RELEASE_RATE
        step = rate * dt
        if abs(diff) <= step:
            self.current_vol = self.target_vol
        else:
            self.current_vol += step * (1 if diff > 0 else -1)
        eff = self.current_vol * master
        if eff > 0.001 and self.sound is not None:
            if self.channel is None or not self.channel.get_busy():
                self.channel = self.sound.play(loops=-1)
            if self.channel:
                self.channel.set_volume(eff * 0.75, eff * 0.75)
        else:
            if self.channel is not None:
                self.channel.stop()
                self.channel = None


# ── Helper: spelled-out notes of a chord ─────────────────────────────────────

CHROMATIC_NAMES = ["C", "C#", "D", "D#", "E", "F",
                   "F#", "G", "G#", "A", "A#", "B"]


def chord_components(root_idx, quality_idx):
    root_semi = NOTE_SEMITONES[root_idx]
    intervals = CHORD_QUALITIES[quality_idx][1]
    return [CHROMATIC_NAMES[(root_semi + iv) % 12] for iv in intervals]


# ── Gesture templates ────────────────────────────────────────────────────────

def normalize_landmarks(landmarks_21):
    lm = landmarks_21.copy()
    lm -= lm[0]
    scale = np.max(np.linalg.norm(lm, axis=1))
    if scale > 0:
        lm /= scale
    return lm


def load_gesture_definitions(csv_file):
    raw = defaultdict(lambda: np.zeros((21, 3)))
    with open(csv_file, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            key = (row["gesture_name"], row["hand"], row["capture_id"])
            lm_id = int(row["landmark_id"])
            raw[key][lm_id] = [float(row["x"]), float(row["y"]), float(row["z"])]
    gesture_sums  = defaultdict(lambda: np.zeros((21, 3)))
    gesture_count = defaultdict(int)
    for (gesture, hand, _cap), lm_array in raw.items():
        gesture_sums[(gesture, hand)]  += normalize_landmarks(lm_array)
        gesture_count[(gesture, hand)] += 1
    templates = {k: v / gesture_count[k] for k, v in gesture_sums.items()}
    print(f"[+] Loaded {len(templates)} gesture templates:")
    for (g, h), _ in templates.items():
        print(f"    {g:<20} {h}")
    return templates


def classify_hand(landmarks_21_raw, hand_label, templates,
                  threshold=GESTURE_THRESH):
    live = normalize_landmarks(landmarks_21_raw)
    best_gesture, best_dist = None, float("inf")
    for (gesture, hand), template in templates.items():
        if hand != hand_label:
            continue
        dist = np.mean(np.linalg.norm(live - template, axis=1))
        if dist < best_dist:
            best_dist = dist
            best_gesture = gesture
    if best_gesture is None or best_dist > threshold:
        return "other"
    name = best_gesture.lower()
    if "open" in name:
        return "open"
    if "fist" in name or "close" in name:
        return "fist"
    return "other"


# ── Wheel geometry (per-wheel wedge count) ───────────────────────────────────

def build_wheels(frame_w, frame_h):
    radius = int(min(frame_w, frame_h) * WHEEL_RADIUS_FRAC)
    cy = int(frame_h * WHEEL_Y_FRAC)
    # Place wheels symmetrically around the horizontal centre, separated by
    # WHEEL_SEPARATION_FRAC of frame width.
    half_sep = int(frame_w * WHEEL_SEPARATION_FRAC / 2)
    cx_centre = frame_w // 2
    return [
        {"side": "Left",  "role": "root",
         "cx": cx_centre - half_sep,  "cy": cy, "r": radius,
         "dead_r": int(radius * WHEEL_DEADZONE_FRAC),
         "labels": NOTE_NAMES, "n_wedges": N_ROOT_WEDGES},
        {"side": "Right", "role": "quality",
         "cx": cx_centre + half_sep, "cy": cy, "r": radius,
         "dead_r": int(radius * WHEEL_DEADZONE_FRAC),
         "labels": QUALITY_NAMES, "n_wedges": N_QUALITY_WEDGES},
    ]


def wedge_arc_bounds(i, n_wedges):
    """Wedge i's start/end angles for a wheel with n_wedges total."""
    slice_arc = 2 * np.pi / n_wedges
    half_active = slice_arc * (1 - WEDGE_GAP_FRAC) / 2
    centre = (i / n_wedges) * 2 * np.pi - np.pi / 2
    return centre - half_active, centre + half_active


def angle_in_arc(a, start, end):
    def norm(x):
        return ((x + np.pi) % (2 * np.pi)) - np.pi
    a, start, end = norm(a), norm(start), norm(end)
    if start <= end:
        return start <= a <= end
    return a >= start or a <= end


def angle_to_wedge_with_gaps(angle_rad, n_wedges, previously_selected=None):
    for i in range(n_wedges):
        start, end = wedge_arc_bounds(i, n_wedges)
        margin = HYSTERESIS_RAD if i == previously_selected else 0.0
        if angle_in_arc(angle_rad, start - margin, end + margin):
            return i
    return None


def fingertip_in_wheel(fx, fy, wheel, previously_selected=None):
    dx = fx - wheel["cx"]
    dy = fy - wheel["cy"]
    dist = np.hypot(dx, dy)
    if dist > wheel["r"] or dist < wheel["dead_r"]:
        return (dist <= wheel["r"]), None
    angle = np.arctan2(dy, dx)
    return True, angle_to_wedge_with_gaps(angle, wheel["n_wedges"],
                                           previously_selected)


# ── Drawing ───────────────────────────────────────────────────────────────────

def draw_wheel(frame, wheel, active_wedge=None, hand_state=None,
               wedge_levels=None, fingertip=None):
    cx, cy, r = wheel["cx"], wheel["cy"], wheel["r"]
    dead_r = wheel["dead_r"]
    labels = wheel["labels"]
    n_wedges = wheel["n_wedges"]

    overlay = frame.copy()
    cv2.circle(overlay, (cx, cy), r, (30, 30, 35), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

    state_color = {"open":  (100, 255, 100),
                   "fist":  (60, 60, 220),
                   "other": (180, 180, 60)}.get(hand_state, (160, 160, 160))

    for i in range(n_wedges):
        start, end = wedge_arc_bounds(i, n_wedges)
        start_deg = np.degrees(start)
        end_deg   = np.degrees(end)
        center_angle = (start + end) / 2

        if wedge_levels and wedge_levels[i] > 0.05:
            level = wedge_levels[i]
            glow = frame.copy()
            glow_color = (int(80 * level), int(255 * level), int(255 * level))
            cv2.ellipse(glow, (cx, cy), (r, r), 0,
                        start_deg, end_deg, glow_color, -1)
            cv2.circle(glow, (cx, cy), dead_r, (0, 0, 0), -1)
            cv2.addWeighted(glow, 0.35 * level, frame, 1 - 0.35 * level, 0, frame)

        if i == active_wedge:
            sect = frame.copy()
            cv2.ellipse(sect, (cx, cy), (r, r), 0,
                        start_deg, end_deg, state_color, -1)
            cv2.circle(sect, (cx, cy), dead_r, (0, 0, 0), -1)
            cv2.addWeighted(sect, 0.45, frame, 0.55, 0, frame)

        outline_color = (255, 255, 255) if i == active_wedge else (110, 110, 120)
        outline_thick = 2 if i == active_wedge else 1
        cv2.ellipse(frame, (cx, cy), (r, r), 0,
                    start_deg, end_deg, outline_color, outline_thick)
        cv2.ellipse(frame, (cx, cy), (dead_r, dead_r), 0,
                    start_deg, end_deg, outline_color, outline_thick)
        for edge_angle in (start, end):
            ix = int(cx + dead_r * np.cos(edge_angle))
            iy = int(cy + dead_r * np.sin(edge_angle))
            ex = int(cx + r * np.cos(edge_angle))
            ey = int(cy + r * np.sin(edge_angle))
            cv2.line(frame, (ix, iy), (ex, ey), outline_color, outline_thick)

        label = labels[i]
        is_active = (i == active_wedge)
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 1.05 if is_active else 0.8
        thick = 2
        color = (255, 255, 255) if is_active else (210, 210, 220)
        (tw, th), _ = cv2.getTextSize(label, font, scale, thick)
        lx = int(cx + r * 0.78 * np.cos(center_angle))
        ly = int(cy + r * 0.78 * np.sin(center_angle))
        cv2.putText(frame, label, (lx - tw // 2, ly + th // 2),
                    font, scale, color, thick, cv2.LINE_AA)

    cv2.circle(frame, (cx, cy), dead_r, (50, 50, 55), -1)
    cv2.circle(frame, (cx, cy), dead_r, (140, 140, 150), 2)

    centre_text = {"open": "ON", "fist": "MUTE",
                   "other": "—"}.get(hand_state, "OFF")
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), _ = cv2.getTextSize(centre_text, font, 0.7, 2)
    cv2.putText(frame, centre_text,
                (cx - tw // 2, cy + th // 2),
                font, 0.7, state_color, 2, cv2.LINE_AA)

    role_label = "ROOT NOTE" if wheel["role"] == "root" else "CHORD"
    (tw, th), _ = cv2.getTextSize(role_label, font, 0.6, 2)
    cv2.putText(frame, role_label,
                (cx - tw // 2, cy - r - 18),
                font, 0.6, (180, 180, 200), 2, cv2.LINE_AA)

    if fingertip is not None:
        fx, fy = fingertip
        cv2.line(frame, (cx, cy), (fx, fy), state_color, 2, cv2.LINE_AA)
        cv2.circle(frame, (fx, fy), 8, state_color, -1)
        cv2.circle(frame, (fx, fy), 10, (255, 255, 255), 2)


def draw_text_with_bg(frame, text, pos, font_scale=0.6, thickness=1,
                      text_color=(255, 255, 255), bg_color=(0, 0, 0)):
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    x, y = pos
    cv2.rectangle(frame, (x - 6, y - th - 8), (x + tw + 6, y + baseline + 2),
                  bg_color, -1)
    cv2.putText(frame, text, (x, y), font, font_scale,
                text_color, thickness, cv2.LINE_AA)


# ── Main ──────────────────────────────────────────────────────────────────────

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.5,
)

templates = load_gesture_definitions(CSV_FILE)
have_fist = any("fist" in g.lower() or "close" in g.lower()
                for (g, _h) in templates.keys())
if not have_fist:
    print("\n[!] WARNING: no fist templates in CSV — mute behaviour disabled.")

cap = cv2.VideoCapture(CAM_INDEX, cv2.CAP_DSHOW)
if not cap.isOpened():
    print("Webcam not detected")
    raise SystemExit

ret, probe = cap.read()
if not ret:
    print("Could not read from webcam")
    raise SystemExit
FRAME_H, FRAME_W = probe.shape[:2]

cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
fullscreen = START_FULLSCREEN
if fullscreen:
    cv2.setWindowProperty(WINDOW_NAME, cv2.WND_PROP_FULLSCREEN,
                          cv2.WINDOW_FULLSCREEN)

wheels = build_wheels(FRAME_W, FRAME_H)

print("[+] Building chord sounds (this takes a moment)...")
chord_sounds = build_chord_sounds(octave_shift=0)
print(f"[+] Built {len(chord_sounds)} sounds")

MAX_VOICES_PER_CHORD = 4
active_voices = [ChordVoice() for _ in range(MAX_VOICES_PER_CHORD)]
current_chord_key = None

octave_shift  = 0
master_volume = MASTER_VOLUME
last_wedge = {"Left": None, "Right": None}

# Transient HUD: only visible briefly after a setting changes.
# `flash_text` is what to show; `flash_until` is the wall-clock time it expires.
flash_text  = ""
flash_until = 0.0

print("\n[+] Chord-pad mode running")
print("    Left finger picks ROOT NOTE  |  Right finger picks CHORD QUALITY")
print("    Open palm → sustain  |  Fist → mute")
print("    Q quit | F fullscreen | [ ] octave | , . volume\n")

prev_time = time.time()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    now = time.time()
    dt = now - prev_time
    prev_time = now

    wheel_info = {w["side"]: {"wedge": None, "state": None, "fingertip": None}
                  for w in wheels}

    if result.multi_hand_landmarks and result.multi_handedness:
        for hand_landmarks, handedness in zip(result.multi_hand_landmarks,
                                              result.multi_handedness):
            label = handedness.classification[0].label
            color = (255, 180, 60) if label == "Left" else (60, 200, 255)

            mp_drawing.draw_landmarks(
                frame, hand_landmarks, mp_hands.HAND_CONNECTIONS,
                mp_drawing.DrawingSpec(color=color, thickness=2, circle_radius=3),
                mp_drawing.DrawingSpec(color=color, thickness=2),
            )

            lm_array = np.array([[lm.x, lm.y, lm.z]
                                 for lm in hand_landmarks.landmark])
            state = classify_hand(lm_array, label, templates)

            ftip = hand_landmarks.landmark[8]
            fx, fy = int(ftip.x * FRAME_W), int(ftip.y * FRAME_H)

            wheel = next((w for w in wheels if w["side"] == label), None)
            if wheel is None:
                continue

            _in_wheel, wedge = fingertip_in_wheel(
                fx, fy, wheel, previously_selected=last_wedge[label]
            )
            wheel_info[label]["state"]     = state
            wheel_info[label]["fingertip"] = (fx, fy)
            wheel_info[label]["wedge"]     = wedge
            last_wedge[label] = wedge

            wx = int(hand_landmarks.landmark[0].x * FRAME_W)
            wy = int(hand_landmarks.landmark[0].y * FRAME_H)
            draw_text_with_bg(frame, f"{label} [{state.upper()}]",
                              (wx - 30, wy + 30),
                              text_color=color,
                              bg_color=tuple(int(c * 0.3) for c in color))

    left_info  = wheel_info["Left"]
    right_info = wheel_info["Right"]
    root_idx     = left_info["wedge"]
    quality_idx  = right_info["wedge"]
    left_state   = left_info["state"]
    right_state  = right_info["state"]

    # Strict gating: chord requires both fingers on their wheels.
    new_chord_key = (root_idx, quality_idx) if (
        root_idx is not None and quality_idx is not None
    ) else None

    if new_chord_key != current_chord_key:
        if new_chord_key is not None:
            r, q = new_chord_key
            n_notes = len(CHORD_QUALITIES[q][1])
            for pos in range(n_notes):
                active_voices[pos].attach(chord_sounds[(r, q, pos)])
        current_chord_key = new_chord_key

    any_fist  = (left_state == "fist") or (right_state == "fist")
    any_open  = (left_state == "open") or (right_state == "open")

    if current_chord_key is None:
        target = 0.0
    elif any_fist:
        target = 0.0
    elif any_open:
        target = 1.0
    else:
        target = None  # hold

    n_notes = len(CHORD_QUALITIES[current_chord_key[1]][1]) if current_chord_key else 0
    for i, v in enumerate(active_voices):
        if i < n_notes:
            if target is None:
                v.set_target(v.current_vol)
            else:
                v.set_target(target)
        else:
            v.set_target(0.0)
        v.update(dt, master_volume)

    chord_volume = max((v.current_vol for v in active_voices), default=0.0)
    left_levels  = [0.0] * N_ROOT_WEDGES
    right_levels = [0.0] * N_QUALITY_WEDGES
    if current_chord_key is not None:
        left_levels[current_chord_key[0]]  = chord_volume
        right_levels[current_chord_key[1]] = chord_volume

    for wheel in wheels:
        info = wheel_info[wheel["side"]]
        levels = left_levels if wheel["side"] == "Left" else right_levels
        draw_wheel(frame, wheel,
                   active_wedge=info["wedge"],
                   hand_state=info["state"],
                   wedge_levels=levels,
                   fingertip=info["fingertip"])

    # ── HUD ──────────────────────────────────────────────────────────────────
    # Always-on, minimal: just the chord name + components when one is set.
    # Tucked into the top-left corner so it doesn't crowd the wheels.
    if current_chord_key is not None:
        r, q = current_chord_key
        chord_label = NOTE_NAMES[r] + QUALITY_NAMES[q]
        components = chord_components(r, q)
        chord_line = f"{chord_label}  {' '.join(components)}"
        draw_text_with_bg(frame, chord_line, (20, 38),
                          font_scale=0.65, thickness=2,
                          text_color=(255, 255, 255), bg_color=(0, 0, 0))
    else:
        chord_label = "—"

    # Transient flash: shown briefly when octave/volume/fullscreen changes.
    if now < flash_until:
        # Centered horizontally near the top of the frame, big and bold.
        font = cv2.FONT_HERSHEY_SIMPLEX
        (tw, th), _ = cv2.getTextSize(flash_text, font, 1.0, 2)
        fx = (FRAME_W - tw) // 2
        fy = 60
        # Fade-out alpha based on time remaining
        remaining = (flash_until - now) / HUD_DISPLAY_SEC
        alpha = max(0.0, min(1.0, remaining * 1.5))   # full opacity until last 33%
        overlay = frame.copy()
        cv2.rectangle(overlay, (fx - 16, fy - th - 12),
                      (fx + tw + 16, fy + 12), (0, 0, 0), -1)
        cv2.putText(overlay, flash_text, (fx, fy),
                    font, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)

    cv2.imshow(WINDOW_NAME, frame)
    key = cv2.waitKey(1) & 0xFF

    if key == ord('q'):
        break
    elif key == ord('f'):
        fullscreen = not fullscreen
        cv2.setWindowProperty(
            WINDOW_NAME, cv2.WND_PROP_FULLSCREEN,
            cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL,
        )
        flash_text  = f"Fullscreen: {'ON' if fullscreen else 'OFF'}"
        flash_until = now + HUD_DISPLAY_SEC
    elif key == ord(']'):
        octave_shift = min(octave_shift + 1, 2)
        print("[+] Rebuilding chord sounds...")
        chord_sounds = build_chord_sounds(octave_shift)
        if current_chord_key is not None:
            r, q = current_chord_key
            n_notes = len(CHORD_QUALITIES[q][1])
            for pos in range(n_notes):
                active_voices[pos].attach(chord_sounds[(r, q, pos)])
        print(f"  [>] Octave: {octave_shift:+d}")
        flash_text  = f"Octave {octave_shift:+d}"
        flash_until = now + HUD_DISPLAY_SEC
    elif key == ord('['):
        octave_shift = max(octave_shift - 1, -2)
        print("[+] Rebuilding chord sounds...")
        chord_sounds = build_chord_sounds(octave_shift)
        if current_chord_key is not None:
            r, q = current_chord_key
            n_notes = len(CHORD_QUALITIES[q][1])
            for pos in range(n_notes):
                active_voices[pos].attach(chord_sounds[(r, q, pos)])
        print(f"  [>] Octave: {octave_shift:+d}")
        flash_text  = f"Octave {octave_shift:+d}"
        flash_until = now + HUD_DISPLAY_SEC
    elif key == ord('.'):
        master_volume = min(master_volume + 0.05, 1.0)
        flash_text  = f"Volume {int(master_volume * 100)}%"
        flash_until = now + HUD_DISPLAY_SEC
    elif key == ord(','):
        master_volume = max(master_volume - 0.05, 0.0)
        flash_text  = f"Volume {int(master_volume * 100)}%"
        flash_until = now + HUD_DISPLAY_SEC

# Smooth fade-out
for v in active_voices:
    v.set_target(0.0)
for _ in range(40):
    for v in active_voices:
        v.update(0.03, master_volume)
    time.sleep(0.03)

cap.release()
cv2.destroyAllWindows()
pygame.quit()