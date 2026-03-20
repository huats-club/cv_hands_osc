from pygrabber.dshow_graph import FilterGraph
import cv2

def list_cameras():
    print("=== Available Camera Devices (DirectShow) ===")
    graph = FilterGraph()
    devices = graph.get_input_devices()

    for i, device in enumerate(devices):
        print(f"[{i}] {device}")

    print("\n=== Testing OpenCV Access ===")
    for i in range(len(devices)):
        cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
        opened = cap.isOpened()

        if opened:
            ret, frame = cap.read()
            print(f"[{i}] OpenCV: OK, Frame: {ret}")
        else:
            print(f"[{i}] OpenCV: FAILED")

        cap.release()

if __name__ == "__main__":
    list_cameras()