## Harry Potter Invisible Cloak (Green Cloak Version)
## Import libraries
import cv2
import time
import numpy as np

## Preparation for writing the output video
fourcc = cv2.VideoWriter_fourcc(*'XVID')
out = cv2.VideoWriter('output.avi', fourcc, 20.0, (640, 480))

## Reading from webcam
cap = cv2.VideoCapture(0)

## Allow system to sleep for 3 seconds before the webcam starts
time.sleep(3)
count = 0
background = 0

## Capture the background in range of 60 frames
for i in range(60):
    ret, background = cap.read()
background = np.flip(background, axis=1)

## Read every frame from the webcam until the camera is open
while cap.isOpened():
    ret, img = cap.read()
    if not ret:
        break
    count += 1
    img = np.flip(img, axis=1)

    ## Convert the color space from BGR to HSV
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    ## Generate masks to detect green color
    lower_green = np.array([35, 40, 40])   # Lower bound for green
    upper_green = np.array([85, 255, 255]) # Upper bound for green
    mask1 = cv2.inRange(hsv, lower_green, upper_green)

    ## Refine mask (remove noise)
    mask1 = cv2.morphologyEx(mask1, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask1 = cv2.morphologyEx(mask1, cv2.MORPH_DILATE, np.ones((3, 3), np.uint8))

    ## Create an inverted mask to segment out everything except green
    mask2 = cv2.bitwise_not(mask1)

    ## Segment the non-green parts of the frame
    res1 = cv2.bitwise_and(img, img, mask=mask2)

    ## Segment the background to replace green areas
    res2 = cv2.bitwise_and(background, background, mask=mask1)

    ## Final output
    finalOutput = cv2.addWeighted(res1, 1, res2, 1, 0)
    out.write(finalOutput)

    ## Display
    cv2.imshow("Invisible Cloak - Green", finalOutput)

    ## Quit on pressing 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
out.release()
cv2.destroyAllWindows()
