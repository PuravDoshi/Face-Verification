import cv2
import warnings
from mtcnn import MTCNN

warnings.filterwarnings('ignore')
detector = MTCNN()

cap=cv2.VideoCapture(1)
cap.set(3, 640) # 3 is code for 'width'
cap.set(4, 480) # 4 is code for 'height'
cap.set(10, 100) # 10 is code for 'brightness'


# Add a loop to view the video
while True:
    success, img = cap.read() # Reads one frame at a time from the video stream
    output = detector.detect_faces(img)
    print(output)
    if len(output) == 0:
        cv2.imshow("Video: ", img) # Displays the current frame
        continue
    x,y,w,h = output[0]['box']
    # left_eye_X, left_eye_Y = output[0]['keypoints']['left_eye']
    # right_eye_X, right_eye_Y = output[0]['keypoints']['right_eye']
    # nose_X, nose_Y = output[0]['keypoints']['nose']
    # mouth_left_X, mouth_left_Y = output[0]['keypoints']['mouth_left']
    # mouth_right_X, mouth_right_Y = output[0]['keypoints']['mouth_right']
    
    # cv2.circle(img, center = (left_eye_X, left_eye_Y), color = (0,0,255), thickness = 2, radius = 6)
    # cv2.circle(img, center = (right_eye_X, right_eye_Y), color = (0,0,255), thickness = 2, radius = 6)
    # cv2.circle(img, center = (nose_X, nose_Y), color = (0,0,255), thickness = 2, radius = 6)
    # cv2.circle(img, center = (mouth_left_X, mouth_left_Y), color = (0,0,255), thickness = 2, radius = 2)
    # cv2.circle(img, center = (mouth_right_X, mouth_right_Y), color = (0,0,255), thickness = 2, radius = 2)
    cv2.rectangle(img, (x,y), (x+w, y+h), (255,0,0), 2)
    
    cv2.imshow("Video: ", img) # Displays the current frame
    if cv2.waitKey(1) & 0xFF==ord('q'):
        break