
import math


# MediaPipe Face Landmarker indices
EYE_LANDMARKS = {
    "eye_1": {
        "corners": (33, 133),
        "iris": 468,
        "upper": 159,
        "lower": 145
    },
    "eye_2": {
        "corners": (362, 263),
        "iris": 473,
        "upper": 386,
        "lower": 374
    }
}


def get_point(landmarks, index, width, height):
    """Convert a normalized landmark into pixel coordinates."""
    landmark = landmarks[index]

    return (
        landmark.x * width,
        landmark.y * height
    )


def calculate_eye_position(landmarks, eye, width, height):

    # Get eye corners and iris center
    corner_1 = get_point(
        landmarks, eye["corners"][0], width, height
    )

    corner_2 = get_point(
        landmarks, eye["corners"][1], width, height
    )

    iris = get_point(
        landmarks, eye["iris"], width, height
    )

    # Sort corners from left to right in the image
    if corner_1[0] > corner_2[0]:
        corner_1, corner_2 = corner_2, corner_1

    # Calculate horizontal eye direction
    eye_vector = (
        corner_2[0] - corner_1[0],
        corner_2[1] - corner_1[1]
    )

    eye_width = math.hypot(*eye_vector)

    if eye_width < 1e-6:
        return None

    # Normalize horizontal direction
    axis_x = eye_vector[0] / eye_width
    axis_y = eye_vector[1] / eye_width

    # Calculate iris position along the eye axis
    iris_vector = (
        iris[0] - corner_1[0],
        iris[1] - corner_1[1]
    )

    gaze_x = (
        iris_vector[0] * axis_x +
        iris_vector[1] * axis_y
    ) / eye_width

    # Get upper and lower eyelid positions
    upper = get_point(
        landmarks, eye["upper"], width, height
    )

    lower = get_point(
        landmarks, eye["lower"], width, height
    )

    # Calculate average upper/lower eye position
    upper_mid = (
        (upper[0] + corner_1[0] * 0.5 + corner_2[0] * 0.5) / 2,
        (upper[1] + corner_1[1] * 0.5 + corner_2[1] * 0.5) / 2
    )

    lower_mid = (
        (lower[0] + corner_1[0] * 0.5 + corner_2[0] * 0.5) / 2,
        (lower[1] + corner_1[1] * 0.5 + corner_2[1] * 0.5) / 2
    )

    # Calculate vertical direction from upper to lower eyelid
    vertical_vector = (
        lower_mid[0] - upper_mid[0],
        lower_mid[1] - upper_mid[1]
    )

    eye_height = math.hypot(*vertical_vector)

    if eye_height < 1e-6:
        return None

    vertical_x = vertical_vector[0] / eye_height
    vertical_y = vertical_vector[1] / eye_height

    iris_vertical_vector = (
        iris[0] - upper_mid[0],
        iris[1] - upper_mid[1]
    )

    gaze_y = (
        iris_vertical_vector[0] * vertical_x +
        iris_vertical_vector[1] * vertical_y
    ) / eye_height

    return gaze_x, gaze_y


def estimate_gaze(landmarks, width, height):

    eye_positions = {}

    for name, eye in EYE_LANDMARKS.items():

        position = calculate_eye_position(
            landmarks, eye, width, height
        )

        if position is None:
            return None

        eye_positions[name] = position

    # Average the measurements from both eyes
    average_x = (
        eye_positions["eye_1"][0] +
        eye_positions["eye_2"][0]
    ) / 2

    average_y = (
        eye_positions["eye_1"][1] +
        eye_positions["eye_2"][1]
    ) / 2

    return {
        "eye_1": eye_positions["eye_1"],
        "eye_2": eye_positions["eye_2"],
        "average": (average_x, average_y)
    }
