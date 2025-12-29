# Warp perspective - learn to get a bird's eye view of an extracted portion of an image
import cv2
import numpy as np 

img = cv2.imread("/Users/puravdoshi/Downloads/Computer Vision/Resources/cards.png")
width, height = 250, 350

# SOURCE points
# Order: top-left, top-right, bottom-left, bottom-right
pts1 = np.float32([
    [210, 110],   # top-left
    [350, 140],   # top-right
    [180, 300],   # bottom-left
    [320, 330]    # bottom-right
])

# DESTINATION points (perfect rectangle)
pts2 = np.float32([
    [0, 0], # top-left
    [width, 0], # top-right
    [0, height], # bottom-left
    [width, height] # bottom-right
])

# Perspective transform matrix
matrix = cv2.getPerspectiveTransform(pts1, pts2)

# Warp image
imgOutput = cv2.warpPerspective(img, matrix, (width, height))

# Display
cv2.imshow("Original", img)
cv2.imshow("Warped Card", imgOutput)
cv2.waitKey(8000)