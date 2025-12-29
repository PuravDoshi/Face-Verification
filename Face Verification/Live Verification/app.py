import streamlit as st
import cv2
import numpy as np
from mtcnn import MTCNN
from keras_facenet import FaceNet
from scipy.spatial.distance import cosine
from PIL import Image

# Load models ONCE (important)
@st.cache_resource
def load_models():
    detector = MTCNN()
    embedder = FaceNet()
    return detector, embedder

detector, embedder = load_models()

# Core embedding function
def compute_embedding(img):
    """
    Input  : image array (BGR)
    Output : 512-D FaceNet embedding
    """

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    faces = detector.detect_faces(img_rgb)

    face = faces[0]

    left_eye = face['keypoints']['left_eye']
    right_eye = face['keypoints']['right_eye']

    dx = right_eye[0] - left_eye[0]
    dy = right_eye[1] - left_eye[1]
    angle = np.degrees(np.arctan2(dy, dx))

    center = ((left_eye[0] + right_eye[0]) / 2,
            (left_eye[1] + right_eye[1]) / 2)

    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(img, M, (img.shape[1], img.shape[0]))

    rotated_rgb = cv2.cvtColor(rotated, cv2.COLOR_BGR2RGB)
    faces_rot = detector.detect_faces(rotated_rgb)
    if not faces_rot:
        raise ValueError("Face lost after alignment")

    x, y, w, h = faces_rot[0]['box']
    x, y = max(0, x), max(0, y)
    x2 = min(x + w, rotated.shape[1])
    y2 = min(y + h, rotated.shape[0])

    face_crop = rotated[y:y2, x:x2]

    face_crop = cv2.resize(face_crop, (160, 160))
    face_crop = cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB)
    face_crop = np.expand_dims(face_crop, axis=0)

    embedding = embedder.embeddings(face_crop)[0]
    return embedding

# Streamlit UI
st.title("Face Verification System (ID vs Live Face)")

st.markdown("Upload ID Card Image")
id_file = st.file_uploader("Upload ID Card", type=["jpg", "jpeg", "png"])

st.markdown("Capture Live Face")
live_capture = st.camera_input("Capture your face")

if id_file and live_capture:
    try:
        # Load ID image
        id_image = Image.open(id_file)
        id_image = np.array(id_image)
        id_image = cv2.cvtColor(id_image, cv2.COLOR_RGB2BGR)

        # Load live image
        live_image = Image.open(live_capture)
        live_image = np.array(live_image)
        live_image = cv2.cvtColor(live_image, cv2.COLOR_RGB2BGR)

        with st.spinner("Computing embeddings..."):
            id_embedding = compute_embedding(id_image)
            live_embedding = compute_embedding(live_image)

            distance = cosine(id_embedding, live_embedding)

        st.markdown("Verification Result")
        st.write(f"Cosine Distance: {distance:.4f}")

        THRESHOLD = 0.6
        if distance < THRESHOLD:
            st.success("✅ Same Person")
        else:
            st.error("❌ Different Person")

    except Exception as e:
        st.error(f"Error: {e}")
