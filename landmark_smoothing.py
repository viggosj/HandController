class LandmarkSmoother:
    def __init__(self, alpha=0.3):
        self.alpha = alpha

        self.previous_x = None
        self.previous_y = None

    def smooth(self, landmark):
        x = landmark.x
        y = landmark.y

        # Initialize on first detection
        if self.previous_x is None:
            self.previous_x = x
            self.previous_y = y

        else:
            # Apply exponential moving average
            x = self.alpha * x + (1 - self.alpha) * self.previous_x
            y = self.alpha * y + (1 - self.alpha) * self.previous_y

            self.previous_x = x
            self.previous_y = y

        return self.previous_x, self.previous_y

    def reset(self):
        self.previous_x = None
        self.previous_y = None