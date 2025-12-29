import cv2 
import numpy as np 

# Joining images horizontally and vertically
img = cv2.imread("/Users/puravdoshi/Downloads/Computer Vision/Resources/Lenna.png")
imgHor = np.hstack((img, img))
imgVer = np.vstack((img, img))
# cv2.imshow("Image", img)
# cv2.imshow("Horizontally Stacked", imgHor)
# cv2.imshow("Vertically Stacked", imgVer)

""" 
OpenCV cannot stack images if:
1. sizes are different
2. some are grayscale, some are color

The below custom function resizes, color-normalizes, and stacks multiple images into one display image.
"""

def stackImages(scale, imgArray):
    # Number of rows in imgArray
    rows = len(imgArray)
    
    # Number of columns (only valid if imgArray is 2D)
    cols = len(imgArray[0])
    
    # Check if imgArray is a 2D list (multiple rows & columns)
    rowsAvailable = isinstance(imgArray[0], list)
    
    # Reference width and height (taken from first image)
    width = imgArray[0][0].shape[1]
    height = imgArray[0][0].shape[0]

    # -------- CASE 1: imgArray is a 2D list (grid of images) --------
    if rowsAvailable:
        for x in range(rows):          # Loop over rows
            for y in range(cols):      # Loop over columns
                
                # If image size matches reference image
                if imgArray[x][y].shape[:2] == imgArray[0][0].shape[:2]:
                    # Resize using scale factor
                    imgArray[x][y] = cv2.resize(
                        imgArray[x][y], (0, 0), None, scale, scale
                    )
                else:
                    # Resize to match reference image size
                    imgArray[x][y] = cv2.resize(
                        imgArray[x][y],
                        (int(width * scale), int(height * scale))
                    )


                # If image is grayscale, convert it to BGR
                if len(imgArray[x][y].shape) == 2:
                    imgArray[x][y] = cv2.cvtColor(
                        imgArray[x][y], cv2.COLOR_GRAY2BGR
                    )

        # Create a blank image (used as placeholder)
        imageBlank = np.zeros((height, width, 3), np.uint8)

        # Stack images horizontally row by row
        hor = [imageBlank] * rows
        for x in range(rows):
            hor[x] = np.hstack(imgArray[x])

        # Stack all rows vertically
        ver = np.vstack(hor)

    # -------- CASE 2: imgArray is a 1D list (single row) --------
    else:
        for x in range(rows):
            
            # Resize image to match reference
            if imgArray[x].shape[:2] == imgArray[0].shape[:2]:
                imgArray[x] = cv2.resize(
                    imgArray[x], (0, 0), None, scale, scale
                )
            else:
                imgArray[x] = cv2.resize(
                    imgArray[x],
                    (imgArray[0].shape[1], imgArray[0].shape[0]),
                    None, scale, scale
                )

            # Convert grayscale to BGR
            if len(imgArray[x].shape) == 2:
                imgArray[x] = cv2.cvtColor(
                    imgArray[x], cv2.COLOR_GRAY2BGR
                )

        # Stack images horizontally
        ver = np.hstack(imgArray)

    # Return final stacked image
    return ver

imgStack = stackImages(0.5, ([img, img, img]))
cv2.imshow("Stacked Image", imgStack)
cv2.waitKey(8000)
