import cv2
import warnings
from mtcnn import MTCNN

warnings.filterwarnings('ignore')
detector = MTCNN()

img = cv2.imread("/Users/puravdoshi/Downloads/Computer Vision/PHOTO-2025-12-23-16-13-02.jpg")
output = detector.detect_faces(img)
print(output)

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

new_image = img[y:y+h, x:x+w]
new_image=cv2.resize(new_image, (250, 250))
cv2.imshow("Image", new_image)
cv2.waitKey(10000)
