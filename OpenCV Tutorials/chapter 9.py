# Detecting faces using openCV and "haarcascade"

import numpy as np 
import cv2

faceCascade = cv2.CascadeClassifier("/Users/puravdoshi/Downloads/Computer Vision/Resources/haarcascade_frontalface_default.xml")
img = cv2.imread("/Users/puravdoshi/Downloads/Computer Vision/Resources/Lenna.png")
imgGray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

faces = faceCascade.detectMultiScale(imgGray, 1.1, 4) # 1.1 = scale factor, 4 = min. no of neighbors
for (x,y,w,h) in faces:
    cv2.rectangle(img, (x,y), (x+w,y+h), (255,0,0), 2)

cv2.imshow("Result Image", img)
cv2.waitKey(5000)
