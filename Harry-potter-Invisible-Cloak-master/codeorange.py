## Harry Potter Invisible Cloak – Orange color version
## Modified to detect orange instead of red and include stopping the program with 'q'

import cv2
import time
import numpy as np

# Setup for writing the output video
fourcc = cv2.VideoWriter_fourcc(*'XVID')
out = cv2.VideoWriter('output.avi', fourcc, 20.0, (640, 480))

# Reading from webcam
cap = cv2.VideoCapture(0)

# Allow the system to sleep for 3 seconds before the webcam starts
time.sleep(3)
count = 0
background = 0

# Capture the background frame in range of 60 frames
for i in range(60):
    ret, background = cap.read()
background = np.flip(background, axis=1)

# Read every frame from the webcam until the camera is open
while(cap.isOpened()):
    ret, img = cap.read()
    if not ret:
        break
    count += 1
    img = np.flip(img, axis=1)

    # Convert the color space from BGR to HSV
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    # Generate mask to detect orange color
    lower_orange = np.array([10, 100, 20])
    upper_orange = np.array([25, 255, 255])
    mask1 = cv2.inRange(hsv, lower_orange, upper_orange)

    # Open and dilate the mask image to remove noise
    mask1 = cv2.morphologyEx(mask1, cv2.MORPH_OPEN, np.ones((3,3), np.uint8))
    mask1 = cv2.morphologyEx(mask1, cv2.MORPH_DILATE, np.ones((3,3), np.uint8))

    # Create an inverted mask to segment out the orange color from the frame
    mask2 = cv2.bitwise_not(mask1)

    # Segment the orange color part out of the frame using bitwise and with the inverted mask
    res1 = cv2.bitwise_and(img, img, mask=mask2)

    # Create image showing background frame pixels only for the masked region
    res2 = cv2.bitwise_and(background, background, mask=mask1)

    # Generating the final output and writing
    finalOutput = cv2.addWeighted(res1, 1, res2, 1, 0)
    out.write(finalOutput)

    # Show the final output
    cv2.imshow("magic", finalOutput)

    # Stop the program when 'q' is pressed
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release resources and close windows
cap.release()
out.release()
cv2.destroyAllWindows()
