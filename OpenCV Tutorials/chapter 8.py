# Detecting Contours in images
import cv2 
import numpy as np 

img = cv2.imread("/Users/puravdoshi/Downloads/Computer Vision/Resources/shapes.png")
imgContour= img.copy()
imgGray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
imgBlur = cv2.GaussianBlur(imgGray, (7,7), 1)
imgCanny = cv2.Canny(imgBlur, 50, 50)

def getContours(image):
    contours, hierarchy = cv2.findContours(image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    for contour in contours:
        area = cv2.contourArea(contour)
        if area>100:
            cv2.drawContours(imgContour, contour, -1, (255,0,0), 3)
            perimeter = cv2.arcLength(contour, True) # True = contour is closed
            print(perimeter)
            # determining the number of vertices
            vertex = cv2.approxPolyDP(contour, 0.02*perimeter, True)
            print(len(vertex))
            objCor = len(vertex)
            x,y,w,h = cv2.boundingRect(vertex)
            if objCor ==4:
                objectType = "Square"
            else:
                objectType = "None"
            cv2.rectangle(imgContour, (x,y), (x+w, y+h), (0,255,0), 2)
            cv2.putText(imgContour, objectType, (x+(w//2)-10, y+(h//2)-10),cv2.FONT_HERSHEY_COMPLEX, 1,(0,0,0), 2)

# cv2.imshow("Image", img)
# cv2.imshow("Gray", imgGray)
# cv2.imshow("Blur", imgBlur)
# cv2.imshow("Canny", imgCanny)
getContours(imgCanny)
cv2.imshow("Image Contour", imgContour)
cv2.waitKey(5000)