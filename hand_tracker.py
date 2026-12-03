
import cv2
import mediapipe as mp

class HandTracker:

    def __init__(self, model_path="models/hand_landmarker.task"):

        # Initialize MediaPipe Tasks
        BaseOptions = mp.tasks.BaseOptions
        HandLandmarker = mp.tasks.vision.HandLandmarker
        HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
        RunningMode = mp.tasks.vision.RunningMode

        options = HandLandmarkerOptions(
            base_options=BaseOptions(
                model_asset_path=model_path
            ),
            running_mode=RunningMode.VIDEO,
            num_hands=1,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5
        )

        self.detector = HandLandmarker.create_from_options(options)

    def process_frame(self, frame, timestamp_ms):

        # OpenCV uses BGR, MediaPipe expects RGB
        rgb_frame = cv2.cvtColor(
            frame, cv2.COLOR_BGR2RGB
        )

        # Convert the frame to a MediaPipe image
        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame
        )

        # Detect hand landmarks
        results = self.detector.detect_for_video(
            mp_image, timestamp_ms
        )

        return results

    def close(self):
        self.detector.close()
