import cv2
import warnings
from mtcnn import MTCNN

warnings.filterwarnings('ignore')
detector = MTCNN()

img = cv2.imread("/Users/puravdoshi/Downloads/Computer Vision/MTCNN/images/bollywood.jfif")
output = detector.detect_faces(img) # now the output is a list of dictionaries - 1 dictionary per face.
print(output)

for i in output:
    x,y,w,h = i['box']
    left_eye_X, left_eye_Y = i['keypoints']['left_eye']
    right_eye_X, right_eye_Y = i['keypoints']['right_eye']
    nose_X, nose_Y = i['keypoints']['nose']
    mouth_left_X, mouth_left_Y = i['keypoints']['mouth_left']
    mouth_right_X, mouth_right_Y = i['keypoints']['mouth_right']
    
    cv2.circle(img, center = (left_eye_X, left_eye_Y), color = (0,0,255), thickness = 2, radius = 6)
    cv2.circle(img, center = (right_eye_X, right_eye_Y), color = (0,0,255), thickness = 2, radius = 6)
    cv2.circle(img, center = (nose_X, nose_Y), color = (0,0,255), thickness = 2, radius = 6)
    cv2.circle(img, center = (mouth_left_X, mouth_left_Y), color = (0,0,255), thickness = 2, radius = 2)
    cv2.circle(img, center = (mouth_right_X, mouth_right_Y), color = (0,0,255), thickness = 2, radius = 2)
    cv2.rectangle(img, (x,y), (x+w, y+h), (255,0,0), 2)

cv2.imshow("Image", img)
cv2.waitKey(10000)
