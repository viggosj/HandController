
import math


def normalize_landmarks(landmarks, image_width, image_height):
    """
    Convert 21 MediaPipe landmarks into 63 normalized values.

    Coordinates are made relative to the wrist and scaled
    using the distance between the index and pinky MCP joints.
    """

    wrist = landmarks[0]

    # Convert normalized image coordinates into pixel-like coordinates.
    # MediaPipe's z coordinate uses approximately the same scale as x.
    coordinates = []

    for landmark in landmarks:
        coordinates.append((
            landmark.x * image_width,
            landmark.y * image_height,
            landmark.z * image_width
        ))

    wrist_x, wrist_y, wrist_z = coordinates[0]

    # Calculate palm width using landmarks 5 and 17.
    index_mcp = coordinates[5]
    pinky_mcp = coordinates[17]

    palm_width = math.sqrt(
        (index_mcp[0] - pinky_mcp[0]) ** 2 +
        (index_mcp[1] - pinky_mcp[1]) ** 2
    )

    if palm_width < 1e-6:
        return None

    normalized = []

    for x, y, z in coordinates:
        normalized.extend([
            (x - wrist_x) / palm_width,
            (y - wrist_y) / palm_width,
            (z - wrist_z) / palm_width
        ])

    return normalized
