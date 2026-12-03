import cv2
import time
import keyboard
import pyautogui

from hand_tracker import HandTracker
from gesture_detector import GestureDetector
from cursor_controller import CursorController
from landmark_smoothing import LandmarkSmoother

DEBUG = False

# Locate model relative to this script
MODEL_PATH = ("models/hand_landmarker.task")

# Connections between hand landmarks
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17)
]


def draw_landmarks(frame, landmarks):

    height, width, _ = frame.shape
    points = []

    # Convert normalized coordinates to pixel coordinates
    for landmark in landmarks:

        x = int(landmark.x * width)
        y = int(landmark.y * height)

        points.append((x, y))

    # Draw connections between landmarks
    for start, end in HAND_CONNECTIONS:

        cv2.line(
            frame,
            points[start],
            points[end],
            (0, 0, 0),
            2
        )

    # Draw individual landmarks
    for index, point in enumerate(points):

        cv2.circle(
            frame,
            point,
            5,
            (0, 0, 255),
            cv2.FILLED
        )

        # Display landmark index
        cv2.putText(
            frame,
            str(index),
            (point[0] + 5, point[1] - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (255, 255, 255),
            2
        )


def main():

    tracker = HandTracker(MODEL_PATH)
    cursor = CursorController()
    smoother = LandmarkSmoother()
    gd = GestureDetector()

    camera = cv2.VideoCapture(0)
    #camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    #camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    if not camera.isOpened():
        tracker.close()
        raise RuntimeError("Could not open webcam")

    try:

        while True:

            success, frame = camera.read()

            if not success:
                print("Failed to capture frame")
                break

            # Mirror image for more intuitive interaction
            frame = cv2.flip(frame, 1)

            # Generate monotonically increasing timestamp
            timestamp_ms = time.perf_counter_ns() // 1_000_000

            # Process frame
            results = tracker.process_frame(
                frame, timestamp_ms
            )

            # Process detected hands
            if results.hand_landmarks:

                for hand in results.hand_landmarks:

                    draw_landmarks(frame, hand)

                    # Extract index fingertip and move cursor to it
                    index_tip = hand[8]

                    smooth_x, smooth_y = smoother.smooth(index_tip)

                    cursor.move_cursor(smooth_x, smooth_y)

                    # Detect thumb press
                    thumb_pressed, distance = gd.detect_thumb_press(hand)
                    print(f"Thumb-index distance: {distance:.3f}")

                    # Trigger click only when gesture first activates
                    if thumb_pressed and not mouse_button_down:
                        pyautogui.click(button='left')
                        mouse_button_down = True

                    elif not thumb_pressed:
                        mouse_button_down = False

                    height, width, _ = frame.shape

                    x = int(index_tip.x * width)
                    y = int(index_tip.y * height)

                    cv2.putText(
                        frame,
                        f"Index tip: ({x}, {y})",
                        (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 255, 0),
                        2
                    )

            else:
                gd.thumb_pressed = False
                mouse_button_down = False

                cv2.putText(
                    frame,
                    "No hand detected",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 0, 255),
                    2
                )

            cv2.putText(
                frame,
                "Press 'Q' to exit",
                (470, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0,255,0),
                2
            )

            if DEBUG:
                cv2.imshow("Gesture Controller", frame)

            # Press Q to exit
            
            if DEBUG:
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
            elif keyboard.is_pressed('esc'):
                break

    finally:

        camera.release()
        tracker.close()
        cv2.destroyAllWindows()

# Run main
main()
