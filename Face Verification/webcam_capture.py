import numpy as np 
import cv2

cap=cv2.VideoCapture(1)
cv2.namedWindow("Webcam Shot")
cap.set(3, 640) # 3 is code for 'width'
cap.set(4, 480) # 4 is code for 'height'
cap.set(10, 100) # 10 is code for 'brightness'

image_counter = 0

# Add a loop to view the video
while True:
    success, img = cap.read() # Reads one frame at a time from the video stream
    if not success:
        print("Fail to grab image frame")
        break
    
    cv2.imshow("Video: ", img) # Displays the current frame
    
    k = cv2.waitKey(1)
    
    if k%256 == 32:
        img_captured = "Webcam_shot_{}.png".format(image_counter)
        cv2.imwrite(img_captured, img)
        print("Screenshot taken")
        image_counter+=1
    
    elif k & 0xFF==ord('q'):
        break
