
import cv2
import time
import keyboard
import pyautogui

from hand_tracker import HandTracker
from eye_tracker import EyeTracker
from gesture_detector import GestureDetector
from cursor_controller import CursorController
from landmark_smoothing import LandmarkSmoother
from gaze_estimation import estimate_gaze
from gaze_calibration import GazeCalibrator
from gaze_calibration import run_startup_calibration

DEBUG = True

# Model paths
HAND_MODEL_PATH = "models/hand_landmarker.task"
FACE_MODEL_PATH = "models/face_landmarker.task"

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

    for landmark in landmarks:
        x = int(landmark.x * width)
        y = int(landmark.y * height)
        points.append((x, y))

    # Draw hand connections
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

        cv2.putText(
            frame,
            str(index),
            (point[0] + 5, point[1] - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (255, 255, 255),
            2
        )


def draw_iris_landmarks(frame, landmarks):

    height, width, _ = frame.shape

    # Each iris has five landmarks:
    # 468-472: first iris
    # 473-477: second iris

    for center_index in (468, 473):

        # Draw iris boundary landmarks
        for i in range(center_index, center_index + 5):

            landmark = landmarks[i]

            x = int(landmark.x * width)
            y = int(landmark.y * height)

            cv2.circle(
                frame,
                (x, y),
                2,
                (0, 255, 0),
                cv2.FILLED
            )

        # Draw iris center
        center = landmarks[center_index]

        center_x = int(center.x * width)
        center_y = int(center.y * height)

        cv2.circle(
            frame,
            (center_x, center_y),
            5,
            (0, 0, 255),
            cv2.FILLED
        )


def main():

    tracker = HandTracker(HAND_MODEL_PATH)
    eye_tracker = EyeTracker(FACE_MODEL_PATH)

    cursor = CursorController()
    smoother = LandmarkSmoother()
    gd = GestureDetector()

    calibrator = GazeCalibrator()
    # Inside your main loop:
    gaze_x, gaze_y = gaze["average"]

    screen_x, screen_y = calibrator.get_screen_position(
        gaze_x, gaze_y
    )

    pyautogui.moveTo(screen_x, screen_y)

    mouse_button_down = False

    camera = cv2.VideoCapture(0)
    run_startup_calibration(camera, eye_tracker)


    # camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    # camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    if not camera.isOpened():
        tracker.close()
        eye_tracker.close()
        raise RuntimeError("Could not open webcam")

    try:

        while True:

            success, frame = camera.read()

            if not success:
                print("Failed to capture frame")
                break

            # Mirror image for more intuitive interaction
            frame = cv2.flip(frame, 1)
            height, width, _ = frame.shape

            # Generate monotonically increasing timestamp
            timestamp_ms = time.perf_counter_ns() // 1_000_000

            # Process hand tracking
            hand_results = tracker.process_frame(
                frame, timestamp_ms
            )

            # Process eye tracking
            eye_results = eye_tracker.process_frame(
                frame, timestamp_ms
            )

            # --------------------------------
            # HAND TRACKING
            # --------------------------------

            if hand_results.hand_landmarks:

                for hand in hand_results.hand_landmarks:

                    draw_landmarks(frame, hand)

                    # Existing finger-based cursor movement
                    # We will replace this with gaze coordinates later.
                    index_tip = hand[8]

                    smooth_x, smooth_y = smoother.smooth(index_tip)

                    cursor.move_cursor(smooth_x, smooth_y)

                    # Detect thumb press
                    thumb_pressed, distance = gd.detect_thumb_press(hand)

                    if DEBUG:
                        print(f"Thumb-index distance: {distance:.3f}")

                    # Trigger click only when gesture first activates
                    if thumb_pressed and not mouse_button_down:
                        pyautogui.click(button='left')
                        mouse_button_down = True

                    elif not thumb_pressed:
                        mouse_button_down = False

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

            # --------------------------------
            # EYE TRACKING
            # --------------------------------

            # --------------------------------
            # EYE TRACKING
            # --------------------------------

            if eye_results.face_landmarks:

                face = eye_results.face_landmarks[0]

                draw_iris_landmarks(frame, face)

                gaze = estimate_gaze(face, width, height)

                if gaze is not None:

                    gaze_x, gaze_y = gaze["average"]
                    #cursor.move_cursor(gaze_x, gaze_y)


                    cv2.putText(
                        frame,
                        f"Gaze X: {gaze_x:.3f}",
                        (10, 90),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (255, 255, 0),
                        2
                    )

                    cv2.putText(
                        frame,
                        f"Gaze Y: {gaze_y:.3f}",
                        (10, 120),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (255, 255, 0),
                        2
                    )

                else:

                    cv2.putText(
                        frame,
                        "No face detected",
                        (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 0, 255),
                        2
                    )

            # --------------------------------
            # DISPLAY
            # --------------------------------

            cv2.putText(
                frame,
                "Press 'Q' to exit",
                (470, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

            if DEBUG:
                cv2.imshow("Gesture Controller", frame)

            if DEBUG:
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
            if keyboard.is_pressed('esc'):
                break

    finally:
        camera.release()
        tracker.close()
        eye_tracker.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
