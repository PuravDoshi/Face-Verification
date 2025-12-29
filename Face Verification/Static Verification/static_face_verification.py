import cv2
import numpy as np
from mtcnn import MTCNN
from keras_facenet import FaceNet
from scipy.spatial.distance import cosine

# Initialize models once
detector = MTCNN()
embedder = FaceNet()

def extract_face(image_path):
    """
    Loads an image, detects the face, aligns it based on eyes, 
    and returns a 160x160 RGB array.
    """
    # 1. Load image
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not open or find the image: {image_path}")

    # 2. Detect face
    results = detector.detect_faces(img)
    if not results:
        raise ValueError(f"No face detected in {image_path}")

    # Process the first detected face
    face = results[0]
    left_eye = face['keypoints']['left_eye']
    right_eye = face['keypoints']['right_eye']

    # 3. Calculate alignment angle
    dx = right_eye[0] - left_eye[0]
    dy = right_eye[1] - left_eye[1]
    angle = np.degrees(np.arctan2(dy, dx))
    
    # 4. Rotate image to level the eyes
    center = (int((left_eye[0] + right_eye[0]) / 2),
            int((left_eye[1] + right_eye[1]) / 2))
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(img, M, (img.shape[1], img.shape[0]))

    # 5. Re-detect on rotated image for better crop accuracy
    results_rotated = detector.detect_faces(rotated)
    if not results_rotated:
        # Fallback to original box if rotation detection fails
        x, y, w, h = face['box']
    else:
        x, y, w, h = results_rotated[0]['box']

    # 6. Safety Crop (Clip to image boundaries)
    x1, y1 = max(0, x), max(0, y)
    x2, y2 = min(x1 + w, rotated.shape[1]), min(y1 + h, rotated.shape[0])
    
    face_crop = rotated[y1:y2, x1:x2]

    # 7. Final Resize and Color Conversion
    face_resized = cv2.resize(face_crop, (160, 160))
    face_rgb = cv2.cvtColor(face_resized, cv2.COLOR_BGR2RGB)

    return face_rgb

try:
    # Extract faces from both images
    # Note: These are returned as (160, 160, 3) uint8 arrays
    path1 = "//Users/puravdoshi/Downloads/Computer Vision/Face Verification/Dataset/Messi/2.jpg"
    path2 = "/Users/puravdoshi/Downloads/Computer Vision/Face Verification/Dataset/Messi/1.jpg"

    face1 = extract_face(path1)
    face2 = extract_face(path2)

    # Combine into a batch (2, 160, 160, 3)
    # keras-facenet's embeddings() handles normalization internally
    face_batch = np.stack([face1, face2])
    embeddings = embedder.embeddings(face_batch)

    # Calculate Distance
    dist = cosine(embeddings[0], embeddings[1])

    print(f"Face 1 Embedding (first 5): {embeddings[0][:5]}")
    print(f"Face 2 Embedding (first 5): {embeddings[1][:5]}")
    print("-" * 30)
    print(f"Cosine Distance: {dist:.4f}")

    # Classification
    THRESHOLD = 0.5 
    if dist < THRESHOLD:
        print("RESULT: Same Person")
    else:
        print("RESULT: Different Person")

except Exception as e:
    print(f"Error: {e}")