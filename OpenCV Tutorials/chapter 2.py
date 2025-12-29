import cv2
import numpy as np

kernel=np.ones((5,5), np.uint8)
img = cv2.imread("/Users/puravdoshi/Downloads/Computer Vision/Resources/Lenna.png")

# Converting the image to grey scale
imgGray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
# Blurs the image
imgBlur = cv2.GaussianBlur(imgGray, (7,7), 0)
# Detects edges in the image (but they’re thin & broken)
imgCanny = cv2.Canny(img, 100, 100)
# Thickens / expands the detected edges
imgDilation = cv2.dilate(imgCanny, kernel, iterations=1) # kernel contols the shape and strength of dilation and erosion
# Shrinks edges slightly to remove noise
imgEroded = cv2.erode(imgDilation, kernel, iterations=1) # iterations controls how many times the operation is applied

cv2.imshow("Gray Image", imgGray)
cv2.imshow("Blur Image", imgBlur)
cv2.imshow("Canny Image", imgCanny)
cv2.imshow("Dilated Image", imgDilation)
cv2.imshow("Eroded Image", imgEroded)

cv2.waitKey(5000)