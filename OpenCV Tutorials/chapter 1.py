import cv2
print("Package imported!")

# Read an image
img=cv2.imread("/Users/puravdoshi/Downloads/Computer Vision/Resources/Lenna.png")
cv2.imshow("Output: ", img)
# Add a delay to view the image (0 = infinite delay)
cv2.waitKey(2000)

# Read a video
cap=cv2.VideoCapture("/Users/puravdoshi/Downloads/Computer Vision/Resources/test_video.mp4")

# Add a loop to view the video
while True:
    success, img2 = cap.read() # Reads one frame at a time from the video stream
    cv2.imshow("Video: ", img2) # Displays the current frame
    if cv2.waitKey(1) & 0xFF==ord('q'):
        break
    
# Read from a webcam
cap=cv2.VideoCapture(1)
cap.set(3, 640) # 3 is code for 'width'
cap.set(4, 480) # 4 is code for 'height'
cap.set(10, 100) # 10 is code for 'brightness'

# Add a loop to view the video
while True:
    success, img = cap.read() # Reads one frame at a time from the video stream
    cv2.imshow("Video: ", img) # Displays the current frame
    if cv2.waitKey(1) & 0xFF==ord('q'):
        break