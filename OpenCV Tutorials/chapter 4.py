import cv2
import numpy as np

# OpenCV uses BGR, not RGB for images 
img = np.zeros((512,512,3), np.uint8) # 0 = black pixel, 1 = white pixel
# print(img)
# Each pixel is a vector, not a single number. Each pixel = [Blue, Green, Red]
# img[:] = 255,0,0

# Adding shapes to the image
cv2.line(img, (0,0), (img.shape[1], img.shape[0]), (0,255,0), 3)
cv2.rectangle(img, (0,0), (250, 350), (0,0,255), cv2.FILLED) # choose either thickness/cv2.FILLED
cv2.circle(img, (400,50), 30, (255,0,0), 5)

# Adding text to the image
cv2.putText(img, "OPENCV", (300, 200), cv2.FONT_HERSHEY_COMPLEX, 1, (255,0,255), 3)

cv2.imshow("Image", img)
cv2.waitKey(5000)