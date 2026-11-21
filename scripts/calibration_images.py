import time
from datetime import datetime

import cv2

from project_paths import CAPTURE_DIR

# Keep each capture session separate from the bundled images and past captures.
session_dir = CAPTURE_DIR / datetime.now().strftime('%Y%m%d-%H%M%S-%f')
left_dir = session_dir / 'stereoLeft'
right_dir = session_dir / 'stereoRight'
left_dir.mkdir(parents=True)
right_dir.mkdir()
print(f"Saving calibration images to {session_dir}")

# Open the cameras explicitly as left and right
cap_left = cv2.VideoCapture(0)  # Left camera
cap_right = cv2.VideoCapture(1)  # Right camera

num = 0
capture_interval = 4  # Interval in seconds
last_capture_time = time.time()

while cap_left.isOpened() and cap_right.isOpened():

    success_left, img_left = cap_left.read()
    success_right, img_right = cap_right.read()

    if not success_left or not success_right:
        print("Failed to capture images from one or both cameras.")
        break

    current_time = time.time()
    if current_time - last_capture_time >= capture_interval:
        cv2.imwrite(str(left_dir / f'imageL{num}.png'), img_left)
        cv2.imwrite(str(right_dir / f'imageR{num}.png'), img_right)
        print(f"Images saved! {num}")
        num += 1
        last_capture_time = current_time

    cv2.imshow('Left Camera', img_left)
    cv2.imshow('Right Camera', img_right)

    if cv2.waitKey(1) & 0xFF == 27:  # Esc key to exit
        break

cap_left.release()
cap_right.release()
cv2.destroyAllWindows()
