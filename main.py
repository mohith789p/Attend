import os
import sys
import threading

import cv2
from dotenv import load_dotenv

from core.attendance import AttendanceManager
from core.engine import FaceEngine
from server import start_server

load_dotenv()

CAMERA_SOURCE = os.getenv("CAMERA_SOURCE", "0")
FRAME_SKIP = 5
TARGET_WIDTH = 640
TARGET_HEIGHT = 480
DASHBOARD_PORT = int(os.getenv("DASHBOARD_PORT", "5000"))


def parse_source(source: str):
    """Return int for USB index, str for RTSP URL."""
    try:
        return int(source)
    except ValueError:
        return source


def main():
    print("\n+------------------------------------------+")
    print("|   FaceRecognition - Face ID (ONNX Edition)   |")
    print("+------------------------------------------+\n")

    server_thread = threading.Thread(
        target=start_server, args=(DASHBOARD_PORT,), daemon=True
    )
    server_thread.start()
    print(f"  [WEB] Dashboard -> http://localhost:{DASHBOARD_PORT}\n")

    engine = FaceEngine()
    attendance = AttendanceManager()

    source = parse_source(CAMERA_SOURCE)
    cap = cv2.VideoCapture(source)

    if not cap.isOpened():
        print(f"[X] Cannot open camera: {CAMERA_SOURCE}")
        sys.exit(1)

    print(f"  [STREAM] Source: {CAMERA_SOURCE}")
    print(f"  [STREAM] Frame skip: 1:{FRAME_SKIP}")
    print(f"  [STREAM] Resolution: {TARGET_WIDTH}x{TARGET_HEIGHT}")
    print("  [STREAM] Press 'q' to quit\n")

    frame_count = 0
    last_boxes = []
    last_names = []

    while True:
        ret, frame = cap.read()
        if not ret:
            print("  [WARN] Frame read failed, retrying...")
            continue

        frame = cv2.resize(frame, (TARGET_WIDTH, TARGET_HEIGHT))
        frame_count += 1

        # Process every Nth frame to keep CPU load low
        if frame_count % FRAME_SKIP == 0:
            last_boxes = engine.detect(frame)
            last_names = []

            for bbox in last_boxes:
                name = engine.identify(frame, bbox)
                last_names.append(name)

                if attendance.can_record(name):
                    attendance.record(name)

        # Draw results on every frame for smooth display
        for bbox, name in zip(last_boxes, last_names):
            x, y, w, h = bbox
            color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            cv2.putText(
                frame, name, (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2,
            )

        cv2.imshow("Image", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("\n  [DONE] Stream closed.")


if __name__ == "__main__":
    main()
