import cv2
import numpy as np
from mtcnn import MTCNN
from keras_facenet import FaceNet
from scipy.spatial.distance import cosine

# Initialize models
detector = MTCNN()
embedder = FaceNet()

def get_face_embeddings_from_frame(img):
    """
    Detects all faces in a frame, aligns them, and returns 
    a list of embeddings paired with their bounding box area.
    """
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = detector.detect_faces(img_rgb)

    if len(results) < 2:
        raise ValueError(f"Need at least 2 faces (Person + ID), but found {len(results)}")

    face_data = []

    for face in results:
        # 1. Calculate area to distinguish Live vs ID later
        x, y, w, h = face['box']
        area = w * h

        # 2. Alignment Logic
        left_eye = face['keypoints']['left_eye']
        right_eye = face['keypoints']['right_eye']
        
        dx, dy = right_eye[0] - left_eye[0], right_eye[1] - left_eye[1]
        angle = np.degrees(np.arctan2(dy, dx))
        center = (int((left_eye[0] + right_eye[0]) / 2), int((left_eye[1] + right_eye[1]) / 2))

        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        rotated = cv2.warpAffine(img, M, (img.shape[1], img.shape[0]))

        # 3. Crop from rotated image (using original box as estimate for speed)
        # In production, a re-detection here is more accurate but slower
        x1, y1 = max(0, x), max(0, y)
        x2, y2 = min(x1 + w, rotated.shape[1]), min(y1 + h, rotated.shape[0])
        face_crop = rotated[y1:y2, x1:x2]

        # 4. Preprocess for FaceNet
        face_resized = cv2.resize(face_crop, (160, 160), interpolation=cv2.INTER_CUBIC)
        face_rgb = cv2.cvtColor(face_resized, cv2.COLOR_BGR2RGB)
        
        # Store embedding and area - embedder.embeddings expects a batch; we pass one image at a time here
        embedding = embedder.embeddings(np.expand_dims(face_rgb, axis=0))[0]
        face_data.append({'embedding': embedding, 'area': area})

    # Sort faces by area: Largest (Live Person) first, then ID Card face
    face_data.sort(key=lambda x: x['area'], reverse=True)
    
    return face_data

cap = cv2.VideoCapture(1)
print("Position yourself and your ID card in the frame. Press SPACE to verify.")

while True:
    ret, frame = cap.read()
    if not ret: break

    cv2.imshow("Verification - Hold ID Card near face", frame)
    if cv2.waitKey(1) & 0xFF == 32: # SPACE
        captured_frame = frame.copy()
        break

cap.release()
cv2.destroyAllWindows()

try:
    # This returns faces sorted by size: [0] is Live, [1] is ID
    faces = get_face_embeddings_from_frame(captured_frame)
    
    live_embedding = faces[0]['embedding']
    id_embedding = faces[1]['embedding']

    dist = cosine(live_embedding, id_embedding)
    
    print(f"\nDetection successful!")
    print(f"Live Face Area: {faces[0]['area']} px")
    print(f"ID Face Area: {faces[1]['area']} px")
    print(f"Cosine Distance: {dist:.4f}")

    # Threshold for ID-to-Live is usually slightly higher (more lenient) than Live-to-Live because of ID print quality.
    THRESHOLD = 0.55 
    
    if dist < THRESHOLD:
        print("RESULT: ✅ Verification Successful (Same Person)")
    else:
        print("RESULT: ❌ Verification Failed (Different Person)")

except Exception as e:
    print(f"Error: {e}")