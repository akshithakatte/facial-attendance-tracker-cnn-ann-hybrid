import streamlit as st
import numpy as np
import cv2
import pandas as pd
from datetime import datetime
import os
import warnings

# Suppress TensorFlow warnings
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
warnings.filterwarnings('ignore', category=FutureWarning)

import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Dense, Input
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2, preprocess_input

# ==============================
# Utility: Initialize session_state
# ==============================
def init_session_state():
    if "embedding_model" not in st.session_state:
        st.session_state.embedding_model = None
    if "embeddings" not in st.session_state:
        st.session_state.embeddings = []   # list of np.array (embedding vectors)
    if "labels" not in st.session_state:
        st.session_state.labels = []       # list of int labels
    if "class_names" not in st.session_state:
        st.session_state.class_names = []  # index = label id
    if "classifier" not in st.session_state:
        st.session_state.classifier = None
    if "attendance" not in st.session_state:
        st.session_state.attendance = []   # list of dicts: {"name":..., "time":...}


# ==============================
# CNN: Load MobileNetV2 as feature extractor
# ==============================
@st.cache_resource
def load_embedding_model():
    # Suppress TensorFlow warnings
    import os
    os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
    
    # CNN feature extractor: output is a 1280-D vector
    base_model = MobileNetV2(weights="imagenet", include_top=False, pooling="avg")
    return base_model


# ==============================
# Face detection: OpenCV Haar Cascade
# ==============================
@st.cache_resource
def load_face_detector():
    # OpenCV comes with haarcascade path
    face_cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    face_cascade = cv2.CascadeClassifier(face_cascade_path)
    return face_cascade


def detect_faces_bgr(frame_bgr):
    """
    frame_bgr: np.array (H, W, 3) in BGR color space
    returns: list of (x, y, w, h)
    """
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    # Enhanced face detection parameters
    faces = load_face_detector().detectMultiScale(
        gray, 
        scaleFactor=1.1,  # Smaller scale factor for more sensitive detection
        minNeighbors=6,   # More neighbors for better quality
        minSize=(50, 50), # Minimum face size
        maxSize=(400, 400) # Maximum face size
    )
    return faces


# ==============================
# Compute face embedding using MobileNetV2
# ==============================
def get_embedding_from_face(face_bgr):
    """
    face_bgr: cropped face image (BGR)
    returns: 1D embedding vector (np.array)
    """
    # Convert BGR -> RGB
    face_rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
    
    # Enhance image quality
    # Apply histogram equalization to improve contrast
    gray = cv2.cvtColor(face_rgb, cv2.COLOR_RGB2GRAY)
    face_rgb = cv2.cvtColor(cv2.equalizeHist(gray), cv2.COLOR_GRAY2RGB)
    
    # Resize to 224x224 (MobileNetV2 input)
    face_resized = cv2.resize(face_rgb, (224, 224))
    
    # Preprocess for MobileNet
    x = np.expand_dims(face_resized, axis=0).astype("float32")
    x = preprocess_input(x)
    embedding = st.session_state.embedding_model.predict(x, verbose=0)[0]  # shape (1280,)
    
    # L2-normalize for better similarity matching
    embedding = embedding / np.linalg.norm(embedding)
    return embedding


# ==============================
# ANN Classifier
# ==============================
def build_ann_classifier(embedding_dim, num_classes):
    model = Sequential([
        Input(shape=(embedding_dim,)),
        Dense(256, activation="relu"),
        Dense(128, activation="relu"),
        Dense(64, activation="relu"),
        Dense(num_classes, activation="softmax")
    ])
    model.compile(
        optimizer="adam",
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model


# ==============================
# Attendance Helper
# ==============================
def mark_attendance(name):
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    st.session_state.attendance.append({"name": name, "time": now})


# ==============================
# Auto-train ANN when enough data is available
# ==============================
def train_ann_if_possible():
    """Train ANN classifier if we have enough data"""
    if len(st.session_state.embeddings) >= 2:  # Need at least 2 samples
        try:
            X = np.vstack(st.session_state.embeddings)
            y = np.array(st.session_state.labels)
            
            num_classes = len(st.session_state.class_names)
            y_cat = to_categorical(y, num_classes)
            
            embedding_dim = X.shape[1]
            model = build_ann_classifier(embedding_dim, num_classes)
            
            # Use validation_split only if we have enough samples
            validation_split = 0.2 if len(X) >= 5 else 0.0
            
            model.fit(
                X, y_cat,
                epochs=50,  # Increased epochs for better training
                batch_size=4,  # Smaller batch size for better learning
                validation_split=validation_split,
                verbose=0
            )
            
            st.session_state.classifier = model
            return True
        except Exception as e:
            st.error(f"Training failed: {str(e)}")
            return False
    return False


# ==============================
# Streamlit UI
# ==============================
def main():
    st.set_page_config(page_title="Face Recognition Attendance", layout="wide")

    init_session_state()
    if st.session_state.embedding_model is None:
        with st.spinner("Loading CNN (MobileNetV2) model..."):
            st.session_state.embedding_model = load_embedding_model()

    st.title("🧠 Face Recognition Attendance System (Streamlit + CNN + ANN)")
    st.caption("All data is **in-memory only**. Restarting the app clears all faces and attendance.")

    tab_register, tab_attend, tab_view = st.tabs(
        ["1️⃣ Register Users", "2️⃣ Take Attendance", "3️⃣ View Attendance"]
    )

    # ==========================
    # TAB 1: Register Users
    # ==========================
    with tab_register:
        st.header("1️⃣ Register Users (Add New Faces)")

        name = st.text_input("Enter user name:")
        st.write("Capture face using webcam.")

        st.subheader("📷 Webcam Capture")
        cam_image = st.camera_input("Capture face image")

        if st.button("➕ Add Face"):
            if not name.strip():
                st.error("Please enter a name.")
            elif cam_image is None:
                st.error("Please capture an image using webcam.")
            else:
                image_source = cam_image
                # Read the image into OpenCV BGR format
                file_bytes = np.asarray(bytearray(image_source.read()), dtype=np.uint8)
                frame_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

                faces = detect_faces_bgr(frame_bgr)
                if len(faces) == 0:
                    st.warning("No face detected. Try again with a clearer face.")
                else:
                    # Use first detected face (simplification)
                    x, y, w, h = faces[0]
                    
                    # Quality check - ensure face is not too small
                    if w < 50 or h < 50:
                        st.warning("Detected face is too small. Please provide a clearer image.")
                    else:
                        face_bgr = frame_bgr[y:y + h, x:x + w]
                        embedding = get_embedding_from_face(face_bgr)

                        # Map name -> label
                        if name not in st.session_state.class_names:
                            st.session_state.class_names.append(name)
                        label_id = st.session_state.class_names.index(name)

                        st.session_state.embeddings.append(embedding)
                        st.session_state.labels.append(label_id)

                        # Auto-train ANN in background
                        train_ann_if_possible()

                        # Draw bbox for feedback
                        frame_draw = frame_bgr.copy()
                        cv2.rectangle(frame_draw, (x, y), (x + w, y + h), (0, 255, 0), 2)
                        cv2.putText(frame_draw, name, (x, y - 10),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

                        st.success(f"Face added for user: {name}")
                        st.image(cv2.cvtColor(frame_draw, cv2.COLOR_BGR2RGB),
                                 caption="Detected face", use_column_width=True)

        st.markdown("---")
        st.subheader("Current Registered Embeddings")
        st.write(f"Total embeddings: **{len(st.session_state.embeddings)}**")
        st.write(f"Registered users: **{st.session_state.class_names}**")

    # TAB 3: Take Attendance
    # ==========================
    with tab_attend:
        st.header("3️⃣ Take Attendance (Recognize Faces)")

        if st.session_state.classifier is None:
            st.info("Add at least 2 faces to enable automatic training and recognition.")
        else:
            st.write("Use webcam to capture and recognize faces.")
            conf_threshold = st.slider(
                "Confidence threshold",
                min_value=0.3,
                max_value=0.99,
                value=0.7,
                step=0.01
            )

            cam_image_att = st.camera_input("Capture image for recognition")

            if cam_image_att is not None and st.button("📌 Recognize & Mark Attendance"):
                file_bytes = np.asarray(bytearray(cam_image_att.read()), dtype=np.uint8)
                frame_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

                faces = detect_faces_bgr(frame_bgr)
                if len(faces) == 0:
                    st.warning("No face detected. Try again.")
                else:
                    frame_draw = frame_bgr.copy()
                    recognized_any = False

                    for (x, y, w, h) in faces:
                        # Extract face with better quality
                        face_bgr = frame_bgr[y:y + h, x:x + w]
                        
                        # Quality check - ensure face is not too small
                        if w < 50 or h < 50:
                            continue  # Skip small faces
                        
                        embedding = get_embedding_from_face(face_bgr)
                        embedding = np.expand_dims(embedding, axis=0)

                        # ANN prediction
                        probs = st.session_state.classifier.predict(embedding, verbose=0)[0]
                        pred_idx = int(np.argmax(probs))
                        confidence = float(np.max(probs))
                        name = st.session_state.class_names[pred_idx]

                        label_text = f"{name} ({confidence:.2f})"

                        # Draw bbox
                        color = (0, 255, 0) if confidence >= conf_threshold else (0, 0, 255)
                        cv2.rectangle(frame_draw, (x, y), (x + w, y + h), color, 2)
                        cv2.putText(frame_draw, label_text, (x, y - 10),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

                        # Mark attendance
                        if confidence >= conf_threshold:
                            mark_attendance(name)
                            recognized_any = True

                    st.image(cv2.cvtColor(frame_draw, cv2.COLOR_BGR2RGB),
                             caption="Recognition result", use_column_width=True)

                    if recognized_any:
                        st.success("Attendance marked for recognized faces ✅")
                    else:
                        st.warning("Faces detected but confidence below threshold. Not marked.")

    # ==========================
    # TAB 3: View Attendance
    # ==========================
    with tab_view:
        st.header("3️⃣ View Attendance")

        if len(st.session_state.attendance) == 0:
            st.info("No attendance records yet.")
        else:
            df = pd.DataFrame(st.session_state.attendance)
            st.dataframe(df, use_container_width=True)

            csv = df.to_csv(index=False).encode("utf-8")
            st.download_button(
                "⬇️ Download attendance as CSV",
                data=csv,
                file_name="attendance.csv",
                mime="text/csv"
            )

        st.markdown("---")
        if st.button("🧹 Clear all data (faces + attendance)"):
            st.session_state.embeddings = []
            st.session_state.labels = []
            st.session_state.class_names = []
            st.session_state.classifier = None
            st.session_state.attendance = []
            st.success("All in-memory data cleared. (It also resets whenever you restart the app.)")


if __name__ == "__main__":
    main()
