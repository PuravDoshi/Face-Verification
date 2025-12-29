import cv2
import numpy as np 

cap=cv2.VideoCapture(1)
cap.set(3, 640) # 3 is code for 'width'
cap.set(4, 480) # 4 is code for 'height'
cap.set(10, 150) # 10 is code for 'brightness'
minArea = 500

numPlateCascade = cv2.CascadeClassifier("/Users/puravdoshi/Downloads/Computer Vision/Resources/haarcascade_russian_plate_number.xml")

# Add a loop to view the video
while True:
    success, img = cap.read() # Reads one frame at a time from the video stream
    imgGray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    plate = numPlateCascade.detectMultiScale(imgGray, 1.1, 10) # 1.1 = scale factor, 4 = min. no of neighbors
    for (x,y,w,h) in plate:
        area = w*h
        if area > minArea:
            cv2.rectangle(img, (x,y), (x+w,y+h), (255,0,0), 2)
            cv2.putText(img, "Number Plate", (x, y-5), cv2.FONT_HERSHEY_COMPLEX_SMALL, 1, (255,0,0), 2)
            imgRoi = img[y:y+h, x:x+w]
            cv2.imshow("Region of Interest", imgRoi)
            
    cv2.imshow("Result Image", img)
    
    if cv2.waitKey(1) & 0xFF==ord('q'):
        break