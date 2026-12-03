
import cv2
import time
import numpy as np
import pyautogui

from gaze_estimation import estimate_gaze


class GazeCalibrator:
    def __init__(self):
        self.screen_width, self.screen_height = pyautogui.size()
        self.x_coefficients = None
        self.y_coefficients = None

    def calibrate(self, samples):
        A = np.array([
            [gx, gy, 1]
            for gx, gy, sx, sy in samples
        ])

        target_x = np.array([s[2] for s in samples])
        target_y = np.array([s[3] for s in samples])

        self.x_coefficients = np.linalg.lstsq(
            A, target_x, rcond=None
        )[0]

        self.y_coefficients = np.linalg.lstsq(
            A, target_y, rcond=None
        )[0]

    def get_screen_position(self, gaze_x, gaze_y):
        if self.x_coefficients is None:
            return None

        A = np.array([gaze_x, gaze_y, 1])

        x = A @ self.x_coefficients
        y = A @ self.y_coefficients

        x = np.clip(x, 0, self.screen_width - 1)
        y = np.clip(y, 0, self.screen_height - 1)

        return int(x), int(y)


def run_startup_calibration(camera, eye_tracker):

    calibrator = GazeCalibrator()

    w = calibrator.screen_width
    h = calibrator.screen_height

    # Nine target positions, covering most of the screen
    positions = [
        (0.1, 0.1), (0.5, 0.1), (0.9, 0.1),
        (0.1, 0.5), (0.5, 0.5), (0.9, 0.5),
        (0.1, 0.9), (0.5, 0.9), (0.9, 0.9)
    ]

    samples = []

    window = "Gaze Calibration"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(
        window,
        cv2.WND_PROP_FULLSCREEN,
        cv2.WINDOW_FULLSCREEN
    )

    print("Starting gaze calibration...")

    try:
        for i, (px, py) in enumerate(positions):

            target_x = int(px * (w - 1))
            target_y = int(py * (h - 1))

            measurements = []

            start_time = time.time()

            while time.time() - start_time < 3.0:

                ret, frame = camera.read()

                if not ret:
                    continue

                frame = cv2.flip(frame, 1)

                height, width, _ = frame.shape

                timestamp_ms = (
                    time.perf_counter_ns() // 1_000_000
                )

                eye_results = eye_tracker.process_frame(
                    frame, timestamp_ms
                )

                # Resize camera image to fill the screen
                display = cv2.resize(frame, (w, h))

                # Draw calibration target
                cv2.circle(
                    display,
                    (target_x, target_y),
                    18,
                    (0, 255, 0),
                    -1
                )

                cv2.circle(
                    display,
                    (target_x, target_y),
                    28,
                    (255, 255, 255),
                    2
                )

                cv2.putText(
                    display,
                    f"Calibration {i + 1}/9",
                    (30, 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (255, 255, 255),
                    2
                )

                cv2.putText(
                    display,
                    "Look at the green target",
                    (30, 90),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (255, 255, 255),
                    2
                )

                elapsed = time.time() - start_time

                # First 1.5 seconds are for settling
                if elapsed >= 1.5:
                    if eye_results.face_landmarks:
                        face = eye_results.face_landmarks[0]

                        gaze = estimate_gaze(
                            face, width, height
                        )

                        if gaze is not None:
                            gx, gy = gaze["average"]
                            measurements.append((gx, gy))

                cv2.imshow(window, display)

                if cv2.waitKey(1) & 0xFF == 27:
                    raise KeyboardInterrupt

            if len(measurements) < 10:
                raise RuntimeError(
                    f"Not enough gaze measurements at point {i + 1}. "
                    "Check camera visibility and try again."
                )

            # Median reduces the effect of noisy measurements
            gaze_x = float(np.median(
                [m[0] for m in measurements]
            ))

            gaze_y = float(np.median(
                [m[1] for m in measurements]
            ))

            samples.append((
                gaze_x,
                gaze_y,
                target_x,
                target_y
            ))

            print(
                f"Point {i + 1}/9 collected: "
                f"X={gaze_x:.4f}, Y={gaze_y:.4f}"
            )

        calibrator.calibrate(samples)

        print("Calibration complete!")

        return calibrator

    finally:
        cv2.destroyWindow(window)
