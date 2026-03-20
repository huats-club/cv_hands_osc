# cvhand_osc
A real-time hand gesture detection system built with MediaPipe and OpenCV. Captures custom gestures from a webcam, matches them against a personal gesture dictionary, and broadcasts recognised gestures over OSC (Open Sound Control) to any compatible receiver.

---

## Setup

### 1. Create Conda Environment

```bash
conda create --name <env_name> python=3.10.0
conda activate <env_name>
```

### 2. Install Dependencies

Save the following as `requirements.txt`:

```
opencv-python
mediapipe==0.10.9
pyautogui
pynput
numpy
pygrabber
python-osc==1.8.1
```

Then install:

```bash
pip install -r requirements.txt
```

---

## Project Files

| File | Description |
|------|-------------|
| `detect_webcam.py` | Scans and lists all video devices connected to your computer. Use this first to identify the correct device number for your webcam. |
| `gesture_definitions.csv` | The gesture dictionary. Stores the 21 landmark coordinates per capture used for gesture matching. Do not edit manually. |
| `gesture_save.py` | Capture tool to record and append new gestures into `gesture_definitions.csv`. Run this whenever you want to add or retrain a gesture. |
| `gesture_main.py` | Loads `gesture_definitions.csv`, detects hands via webcam, and evaluates gestures in real time with on-screen display. |
| `gesture_main_osc.py` | Same as `gesture_main.py` but with OSC client functionality — sends the recognised gesture name as an OSC message to a configured receiver. |

---

## System Flow

```mermaid
flowchart LR
    CSV["gesture_definitions.csv\n(gesture dictionary)"]
    MAIN["gesture_main_osc.py\n(detection + matching)"]
    CLIENT["OSC Message\n(gesture name string)"]
    SERVER["OSC Server\n(receiver device)"]

    CSV -->|"loaded on startup"| MAIN
    MAIN -->|"sends on gesture change"| CLIENT
    CLIENT -->|"UDP  /gesture"| SERVER
```

---

## OSC Configuration

At the top of `gesture_main_osc.py`, edit these variables to match your receiver:

```python
OSC_IP      = "192.168.1.100" or "127.0.0.1"   # IP of the receiving device
OSC_PORT    = 2000              # Port of the receiving device
OSC_ADDRESS = "/gesture"        # OSC address
```

### Debounce Tuning

To reduce flickering / oversensitive triggering:

```python
CONFIRM_FRAMES = 8      # frames gesture must hold before OSC fires
OSC_COOLDOWN   = 0.5    # seconds between consecutive OSC messages
```

| Use Case | `CONFIRM_FRAMES` | `OSC_COOLDOWN` |
|----------|-----------------|----------------|
| Fast / responsive | 5 | 0.3 |
| Balanced (default) | 8 | 0.5 |
| Slow / deliberate | 12 | 1.0 |

---

## Workflow

1. **Find your webcam device number** — run `detect_webcam.py` and note the device index
2. **Capture gestures** — run `gesture_save.py`, press `G` to name a gesture, `Space` to capture (3–5 times per gesture recommended)
3. **Run detection** — run `gesture_main.py` to verify gestures are recognised correctly on screen
4. **Send OSC** — run `gesture_main_osc.py` to broadcast recognised gestures to your OSC receiver