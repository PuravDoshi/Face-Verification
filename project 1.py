import cv2
import numpy as np 

cap=cv2.VideoCapture(1)
cap.set(3, 640) # 3 is code for 'width'
cap.set(4, 480) # 4 is code for 'height'
cap.set(10, 150) # 10 is code for 'brightness'

faceCascade = cv2.CascadeClassifier("/Users/puravdoshi/Downloads/Computer Vision/Resources/haarcascade_frontalface_default.xml")

# Add a loop to view the video
while True:
    success, img = cap.read() # Reads one frame at a time from the video stream
    imgGray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = faceCascade.detectMultiScale(imgGray, 1.1, 4) # 1.1 = scale factor, 4 = min. no of neighbors
    for (x,y,w,h) in faces:
        cv2.rectangle(img, (x,y), (x+w,y+h), (255,0,0), 2)
    cv2.imshow("Result Image", img)
    if cv2.waitKey(1) & 0xFF==ord('q'):
        break