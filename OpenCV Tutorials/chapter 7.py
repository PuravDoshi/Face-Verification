import cv2
import numpy as np 

def empty(a):
    pass

cv2.namedWindow("Trackbars") # creates a window with a specific name so OpenCV can later modify or attach controls (like trackbars) to that window
cv2.resizeWindow("Trackbars", 640, 240)

# These lines create interactive sliders (trackbars) to tune HSV color ranges in real time for color detection and masking. 
# Color detection in HSV works by selecting a range, not a single value.
cv2.createTrackbar("Hue Min", "Trackbars", 0, 179, empty)
cv2.createTrackbar("Hue Max", "Trackbars", 179, 179, empty)
cv2.createTrackbar("Sat Min", "Trackbars", 0, 255, empty)
cv2.createTrackbar("Sat Max", "Trackbars", 255, 255, empty)
cv2.createTrackbar("Val Min", "Trackbars", 0, 255, empty)
cv2.createTrackbar("Val Max", "Trackbars", 255, 255, empty)

img = cv2.imread("/Users/puravdoshi/Downloads/Computer Vision/Resources/lambo.jpg")
while True:
    imgHSV = cv2.cvtColor(img, cv2.COLOR_BGR2HSV) # An HSV image represents colors using Hue (color), Saturation (intensity), and Value (brightness) instead of RGB, making color detection easier and more robust to lighting changes
    h_min=cv2.getTrackbarPos("Hue Min", "Trackbars")
    h_max=cv2.getTrackbarPos("Hue Max", "Trackbars")
    s_min=cv2.getTrackbarPos("Sat Min", "Trackbars")
    s_max=cv2.getTrackbarPos("Sat Max", "Trackbars")
    v_min=cv2.getTrackbarPos("Val Min", "Trackbars")
    v_max=cv2.getTrackbarPos("Val Max", "Trackbars")
    print(h_min, h_max, s_min, s_max, v_min, v_max)
    lower=np.array([h_min, s_min, v_min])
    upper=np.array([h_max, s_max, v_max])
    mask=cv2.inRange(imgHSV, lower, upper)
    
    cv2.imshow("Image", img)
    cv2.imshow("HSV Image", imgHSV)
    cv2.imshow("Mask", mask)
    cv2.waitKey(1)