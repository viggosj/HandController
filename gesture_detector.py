import math

class GestureDetector:
    def __init__(self, press_threshold=0.5, release_threshold=0.6):
        self.press_threshold = press_threshold
        self.release_threshold = release_threshold
        self.thumb_pressed = False

    def detect_thumb_press(self, landmarks):
        thumb_tip = landmarks[4]
        index_pip = landmarks[6]

        # Distance between thumb tip and index PIP
        distance = math.sqrt(
            (thumb_tip.x - index_pip.x) ** 2 +
            (thumb_tip.y - index_pip.y) ** 2
        )

        # Normalize using palm width
        index_mcp = landmarks[5]
        pinky_mcp = landmarks[17]

        palm_width = math.sqrt(
            (index_mcp.x - pinky_mcp.x) ** 2 +
            (index_mcp.y - pinky_mcp.y) ** 2
        )

        if palm_width == 0:
            return False, 0

        normalized_distance = distance / palm_width

        # Hysteresis: separate press and release thresholds
        if not self.thumb_pressed:
            if normalized_distance < self.press_threshold:
                self.thumb_pressed = True
        else:
            if normalized_distance > self.release_threshold:
                self.thumb_pressed = False

        return self.thumb_pressed, normalized_distance