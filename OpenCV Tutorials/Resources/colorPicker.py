import cv2
import numpy as np

# Dummy callback function - Trackbars REQUIRE a callback
def empty(a):
    pass

cap = cv2.VideoCapture(1)
cap.set(3, 640)   # width
cap.set(4, 480)   # height
cap.set(10, 100)

# Create window for trackbars
cv2.namedWindow("HSV")
cv2.resizeWindow("HSV", 640, 240)

# Create HSV trackbars
cv2.createTrackbar("HUE Min", "HSV", 0, 179, empty)
cv2.createTrackbar("HUE Max", "HSV", 179, 179, empty)

cv2.createTrackbar("SAT Min", "HSV", 0, 255, empty)
cv2.createTrackbar("SAT Max", "HSV", 255, 255, empty)

cv2.createTrackbar("VAL Min", "HSV", 0, 255, empty)
cv2.createTrackbar("VAL Max", "HSV", 255, 255, empty)


while True:
    success, img = cap.read()
    if not success:
        break

    # Convert BGR image to HSV
    imgHSV = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    # Read trackbar positions
    h_min = cv2.getTrackbarPos("HUE Min", "HSV")
    h_max = cv2.getTrackbarPos("HUE Max", "HSV")
    s_min = cv2.getTrackbarPos("SAT Min", "HSV")
    s_max = cv2.getTrackbarPos("SAT Max", "HSV")
    v_min = cv2.getTrackbarPos("VAL Min", "HSV")
    v_max = cv2.getTrackbarPos("VAL Max", "HSV")

    # print(h_min, h_max, s_min, s_max, v_min, v_max)

    # Create lower and upper HSV bounds
    lower = np.array([h_min, s_min, v_min])
    upper = np.array([h_max, s_max, v_max])

    # Create mask
    mask = cv2.inRange(imgHSV, lower, upper)
    
    # Apply mask to original image
    result = cv2.bitwise_and(img, img, mask=mask)
    
    maskBGR = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
    # stacked = np.hstack([img, maskBGR, result])
    cv2.imshow("Result", result)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Cleanup
cap.release()
cv2.destroyAllWindows()
