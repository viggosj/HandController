
import cv2
import csv
import time
import uuid

from pathlib import Path
from hand_tracker import HandTracker
from preprocessing import normalize_landmarks


# ---------- Configuration ----------

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "models" / "hand_landmarker.task"
DATASET_DIR = BASE_DIR / "dataset"
DATASET_PATH = DATASET_DIR / "landmarks.csv"

CAMERA_INDEX = 0
SAMPLE_INTERVAL = 0.1  # 100 ms between samples

GESTURES = {
    0: "Neutral",
    1: "Left Click",
    2: "Fist",
    3: "Open Palm"
}


# ---------- CSV setup ----------

def create_headers():
    headers = []

    for i in range(21):
        headers.extend([
            f"x{i}",
            f"y{i}",
            f"z{i}"
        ])

    headers.extend(["label", "session_id"])

    return headers


# ---------- Main collection program ----------

def main():

    print("1. Starting program", flush=True)

    DATASET_DIR.mkdir(exist_ok=True)
    session_id = str(uuid.uuid4())

    print("2. Preparing CSV", flush=True)

    file_exists = DATASET_PATH.exists() and DATASET_PATH.stat().st_size > 0

    csv_file = open(DATASET_PATH, "a", newline="")
    writer = csv.writer(csv_file)

    if not file_exists:
        writer.writerow(create_headers())

    print("3. Initializing MediaPipe", flush=True)

    tracker = HandTracker(str(MODEL_PATH))

    print("4. MediaPipe initialized", flush=True)

    camera = cv2.VideoCapture(CAMERA_INDEX)

    print("5. Webcam initialization attempted", flush=True)

    if not camera.isOpened():
        print("Could not open webcam", flush=True)
        csv_file.close()
        tracker.close()
        return

    print("6. Webcam opened successfully", flush=True)

    # Continue with the rest of your existing code...

    selected_label = 0
    recording = False
    last_sample_time = 0

    sample_counts = {label: 0 for label in GESTURES}

    print("Data collection started.")
    print("Press 0-3 to select a gesture.")
    print("SPACE to start/stop recording.")
    print("Q to quit.")

    try:
        while True:

            success, frame = camera.read()

            if not success:
                print("Failed to capture frame.")
                break

            # Mirror the camera image.
            frame = cv2.flip(frame, 1)

            height, width = frame.shape[:2]

            timestamp_ms = time.perf_counter_ns() // 1_000_000

            results = tracker.process_frame(frame, timestamp_ms)

            hand_detected = False

            if results.hand_landmarks:

                hand = results.hand_landmarks[0]
                hand_detected = True

                # Draw the detected landmarks.
                for landmark in hand:
                    x = int(landmark.x * width)
                    y = int(landmark.y * height)

                    cv2.circle(frame, (x, y), 3, (0, 255, 0), -1)

                # Only collect samples when recording.
                current_time = time.perf_counter()

                if recording and current_time - last_sample_time >= SAMPLE_INTERVAL:

                    features = normalize_landmarks(
                        hand,
                        width,
                        height
                    )

                    if features is not None:

                        row = features + [
                            selected_label,
                            session_id
                        ]

                        writer.writerow(row)
                        csv_file.flush()

                        sample_counts[selected_label] += 1

                        last_sample_time = current_time

            # ---------- Display information ----------

            gesture_name = GESTURES[selected_label]

            cv2.putText(
                frame,
                f"Gesture: {selected_label} - {gesture_name}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )

            status = "RECORDING" if recording else "NOT RECORDING"
            color = (0, 0, 255) if recording else (200, 200, 200)

            cv2.putText(
                frame,
                status,
                (10, 65),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                color,
                2
            )

            cv2.putText(
                frame,
                f"Samples: {sample_counts[selected_label]}",
                (10, 100),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )

            if not hand_detected:
                cv2.putText(
                    frame,
                    "No hand detected",
                    (10, 140),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 0, 255),
                    2
                )

            cv2.imshow("Gesture Data Collection", frame)

            # ---------- Keyboard controls ----------

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break

            elif key in [ord(str(i)) for i in GESTURES]:
                selected_label = int(chr(key))
                recording = False
                print(f"Selected: {GESTURES[selected_label]}")

            elif key == 32:  # SPACE
                recording = not recording
                last_sample_time = 0

                print("Recording started." if recording else "Recording stopped.")

    finally:
        camera.release()
        tracker.close()
        csv_file.close()
        cv2.destroyAllWindows()

        print("\nCollection finished.")

        for label, count in sample_counts.items():
            print(f"{GESTURES[label]}: {count} samples")

        print(f"Dataset saved to: {DATASET_PATH}")


main()
