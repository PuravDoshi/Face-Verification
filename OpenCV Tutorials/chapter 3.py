import cv2
import numpy as np 

img = cv2.imread("/Users/puravdoshi/Downloads/Computer Vision/Resources/lambo.jpg")
print(img.shape) # shows (height, width)

# Resizing the image
imgResize=cv2.resize(img, (1000, 500)) # pass (width, height) as the parameter
print(imgResize.shape)

# Cropping the image
imgCropped = img[0:200, 200: 500] # here [height, width] is used for slicing
print(imgCropped.shape)

cv2.imshow("Original Image", img)
cv2.imshow("Resized Image", imgResize)
cv2.imshow("Cropped Image", imgCropped)
cv2.waitKey(8000)