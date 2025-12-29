import numpy as np 
import cv2
import warnings
from mtcnn import MTCNN

warnings.filterwarnings('ignore')
detector = MTCNN()

img = cv2.imread("/Users/puravdoshi/Downloads/Computer Vision/MTCNN/images/face_align_img.png")
output = detector.detect_faces(img)
print(output)

x,y,w,h = output[0]['box']
left_eye_X, left_eye_Y = output[0]['keypoints']['left_eye']
right_eye_X, right_eye_Y = output[0]['keypoints']['right_eye']
nose_X, nose_Y = output[0]['keypoints']['nose']
mouth_left_X, mouth_left_Y = output[0]['keypoints']['mouth_left']
mouth_right_X, mouth_right_Y = output[0]['keypoints']['mouth_right']

left_eye = (left_eye_X, left_eye_Y)
right_eye = (right_eye_X, right_eye_Y)

dx = right_eye[0] - left_eye[0]
dy = right_eye[1] - left_eye[1]

angle = np.degrees(np.arctan2(dy, dx))
print(angle)

center = ((left_eye_X + right_eye_X)/2, (left_eye_Y + right_eye_Y)/2)
M = cv2.getRotationMatrix2D(center, angle, 1.0)
aligned = cv2.warpAffine(img, M, (img.shape[1], img.shape[0]))

output2 = detector.detect_faces(aligned)
print(output2)

x2,y2,w2,h2 = output2[0]['box']
left_eye_X_2, left_eye_Y_2 = output2[0]['keypoints']['left_eye']
right_eye_X_2, right_eye_Y_2 = output2[0]['keypoints']['right_eye']
nose_X_2, nose_Y_2 = output2[0]['keypoints']['nose']
mouth_left_X_2, mouth_left_Y_2 = output2[0]['keypoints']['mouth_left']
mouth_right_X_2, mouth_right_Y_2 = output2[0]['keypoints']['mouth_right']

cv2.circle(aligned, center = (left_eye_X_2, left_eye_Y_2), color = (0,0,255), thickness = 2, radius = 6)
cv2.circle(aligned, center = (right_eye_X_2, right_eye_Y_2), color = (0,0,255), thickness = 2, radius = 6)
cv2.circle(aligned, center = (nose_X_2, nose_Y_2), color = (0,0,255), thickness = 2, radius = 6)
cv2.circle(aligned, center = (mouth_left_X_2, mouth_left_Y_2), color = (0,0,255), thickness = 2, radius = 2)
cv2.circle(aligned, center = (mouth_right_X_2, mouth_right_Y_2), color = (0,0,255), thickness = 2, radius = 2)
cv2.rectangle(aligned, (x2,y2), (x2+w2, y2+h2), (255,0,0), 2)

cv2.imshow("Original Image", img)
cv2.imshow("Aligned Image", aligned)
cv2.waitKey(15000)
