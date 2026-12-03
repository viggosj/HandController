
import cv2
import numpy as np
import tensorflow as tf

from pathlib import Path
from hand_tracker import HandTracker
from preprocessing import normalize_landmarks


# ---------- Configuration ----------

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "models" / "gesture_classifier.keras"

GESTURES = {
    0: "Fist",
    1: "Left Click",
    2: "Pointing"
}

CONFIDENCE_THRESHOLD = 0.70


def main():

    print("Loading gesture classifier...")

    model = tf.keras.models.load_model(MODEL_PATH)

    print("Initializing hand tracker...")

    tracker = HandTracker(
        str(BASE_DIR / "models" / "hand_landmarker.task")
    )

    camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        tracker.close()
        raise RuntimeError("Could not open webcam")

    print("Prediction started. Press Q to quit.")

    try:
        while True:

            success, frame = camera.read()

            if not success:
                break

            frame = cv2.flip(frame, 1)

            height, width = frame.shape[:2]

            timestamp_ms = cv2.getTickCount() * 1000 / cv2.getTickFrequency()
            timestamp_ms = int(timestamp_ms)

            results = tracker.process_frame(frame, timestamp_ms)

            prediction_text = "No hand detected"
            confidence = 0.0

            if results.hand_landmarks:

                hand = results.hand_landmarks[0]

                features = normalize_landmarks(
                    hand,
                    width,
                    height
                )

                if features is not None:

                    X = np.array([features], dtype=np.float32)

                    probabilities = model.predict(X, verbose=0)[0]

                    predicted_label = int(np.argmax(probabilities))
                    confidence = float(probabilities[predicted_label])

                    if confidence >= CONFIDENCE_THRESHOLD:
                        prediction_text = GESTURES[predicted_label]
                    else:
                        prediction_text = "Uncertain"

                # Draw hand landmarks
                for landmark in hand:
                    x = int(landmark.x * width)
                    y = int(landmark.y * height)

                    cv2.circle(frame, (x, y), 3, (0, 255, 0), -1)

            cv2.putText(
                frame,
                prediction_text,
                (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                f"Confidence: {confidence:.2f}",
                (10, 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )

            cv2.imshow("Gesture Recognition", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        camera.release()
        tracker.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
