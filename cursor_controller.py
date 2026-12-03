import pyautogui

pyautogui.PAUSE = 0
pyautogui.FAILSAFE = False

class CursorController:

    def __init__(self, alpha=1):

        # Get screen resolution
        self.screen_width, self.screen_height = pyautogui.size()
        self.alpha = alpha

        # Previous positions
        self.previous_x = 0
        self.previous_y = 0

    def move_cursor(self, hand_x, hand_y):

        # Convert normalized coordinates to screen pixels
        # Active camera region
        x_min = 0.2
        x_max = 0.8
        y_min = 0.2
        y_max = 0.75

        # Map hand coordinates to the active region
        normalized_x = (hand_x - x_min) / (x_max - x_min)
        normalized_y = (hand_y - y_min) / (y_max - y_min)

        # Clamp coordinates to the active region
        normalized_x = max(0.0, min(1.0, normalized_x))
        normalized_y = max(0.0, min(1.0, normalized_y))

        # Convert to screen coordinates
        x = int(normalized_x * (self.screen_width - 1))
        y = int(normalized_y * (self.screen_height - 1))

        x = self.alpha * x + (1 - self.alpha) * self.previous_x
        y = self.alpha * y + (1 - self.alpha) * self.previous_y

        x = int(x)
        y = int(y)

        self.previous_x = x
        self.previous_y = y

        # Move mouse cursor
        pyautogui.moveTo(x, y)
