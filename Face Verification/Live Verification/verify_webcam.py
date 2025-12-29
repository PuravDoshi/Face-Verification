import cv2
import numpy as np
from mtcnn import MTCNN
from keras_facenet import FaceNet
from scipy.spatial.distance import cosine

# Load models ONCE
detector = MTCNN()
embedder = FaceNet()

# Core embedding function
def compute_embedding(img):
    """
    Input  : image array (BGR)
    Output : 512-D FaceNet embedding
    """

    # Convert to RGB for MTCNN
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # Detect faces
    faces = detector.detect_faces(img_rgb)
    
    # Boundary Case (more than 1 face or no face)
    # if len(faces) != 1:
    #     raise ValueError("Image must contain exactly one face")

    face = faces[0]

    # Eye landmarks
    left_eye = face['keypoints']['left_eye']
    right_eye = face['keypoints']['right_eye']

    # Compute rotation angle
    dx = right_eye[0] - left_eye[0]
    dy = right_eye[1] - left_eye[1]
    angle = np.degrees(np.arctan2(dy, dx))

    # Rotate image
    center = ((left_eye[0] + right_eye[0]) / 2,
            (left_eye[1] + right_eye[1]) / 2)

    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(img, M, (img.shape[1], img.shape[0]))

    # Re-detect after alignment
    rotated_rgb = cv2.cvtColor(rotated, cv2.COLOR_BGR2RGB)
    faces_rot = detector.detect_faces(rotated_rgb)
    if not faces_rot:
        raise ValueError("Face lost after alignment")

    x, y, w, h = faces_rot[0]['box']

    # Safe crop
    x = max(0, x)
    y = max(0, y)
    x2 = min(x + w, rotated.shape[1])
    y2 = min(y + h, rotated.shape[0])

    face_crop = rotated[y:y2, x:x2]

    # Preprocess for FaceNet
    face_crop = cv2.resize(face_crop, (160, 160))
    face_crop = cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB)
    face_crop = np.expand_dims(face_crop, axis=0)  # batch dim

    # Get embedding
    embedding = embedder.embeddings(face_crop)[0]
    return embedding

# STEP 1: Load Aadhar image
AADHAR_PATH = "/Users/puravdoshi/Downloads/Computer Vision/Webcam_shot_1.png"

aadhar_img = cv2.imread(AADHAR_PATH)
if aadhar_img is None:
    raise ValueError("Failed to load Aadhar image")

aadhar_embedding = compute_embedding(aadhar_img)
print("Aadhar embedding ready")

# STEP 2: Webcam capture
cap = cv2.VideoCapture(1)
cv2.namedWindow("Webcam - Press SPACE to Capture")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to read webcam")
        break

    cv2.imshow("Webcam - Press SPACE to Capture", frame)
    key = cv2.waitKey(1)

    if key % 256 == 32: 
        webcam_frame = frame.copy()
        break

    elif key & 0xFF == ord('q'):
        cap.release()
        cv2.destroyAllWindows()
        exit()

cap.release()
cv2.destroyAllWindows()

# STEP 3: Verify
webcam_embedding = compute_embedding(webcam_frame)

distance = cosine(aadhar_embedding, webcam_embedding)
print("Cosine Distance:", distance)

THRESHOLD = 0.5
if distance < THRESHOLD:
    print("RESULT: ✅ Same Person")
else:
    print("RESULT: ❌ Different Person")