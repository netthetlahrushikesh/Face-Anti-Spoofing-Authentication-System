import os
import cv2
import pickle
import numpy as np

# Define paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(BASE_DIR))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
ENCODINGS_FILE = os.path.join(BASE_DIR, "encoded_faces.pickle")

# Face Detection — Caffe SSD (same as inference.py for consistency)
PROTOTXT_PATH = os.path.join(PROJECT_ROOT, "face_detector", "deploy.prototxt")
CAFFEMODEL_PATH = os.path.join(PROJECT_ROOT, "face_detector", "res10_300x300_ssd_iter_140000.caffemodel")

# OpenFace Pre-trained Model for 128-d Embeddings
EMBEDDER_PATH = os.path.join(BASE_DIR, "models", "openface.nn4.small2.v1.t7")

def get_face_embedding(embedder, face_pixels):
    """
    Passes the cropped face through the OpenFace DNN to get a 128-d embedding
    """
    face_blob = cv2.dnn.blobFromImage(
        face_pixels, 1.0 / 255, (96, 96), (0, 0, 0), swapRB=True, crop=False
    )
    embedder.setInput(face_blob)
    vec = embedder.forward()
    return vec.flatten()

import argparse

def encode_faces(target_user=None):
    """
    Reads user images, detects faces with Haarcascade, and extracts embeddings 
    with OpenCV DNN module. Maps embeddings to names and saves to a pickle file.
    If target_user is provided, it only processes that user and appends to the DB.
    """
    print(f"[INFO] Scanning {DATASET_DIR} for faces...")
    
    if not os.path.exists(DATASET_DIR):
        print(f"[ERROR] Dataset directory not found at {DATASET_DIR}")
        return

    if not os.path.exists(EMBEDDER_PATH):
        print(f"[ERROR] Missing OpenFace model file at {EMBEDDER_PATH}")
        return

    # Load the OpenFace model
    embedder = cv2.dnn.readNetFromTorch(EMBEDDER_PATH)

    known_encodings = []
    known_names = []
    
    # If appending a specific user, load the existing database first
    if target_user and os.path.exists(ENCODINGS_FILE):
        try:
            with open(ENCODINGS_FILE, "rb") as f:
                data = pickle.load(f)
                known_encodings = data["encodings"]
                known_names = data["names"]
            print(f"[INFO] Loaded existing DB with {len(known_names)} faces. Appending new user '{target_user}'...")
        except Exception as e:
            print(f"[WARNING] Could not load existing DB: {e}. Starting fresh.")

    # Loop over the image paths
    for root, dirs, files in os.walk(DATASET_DIR):
        name = os.path.basename(root)
        
        # If targeting a specific user, skip all other directories
        if target_user and name != target_user:
            continue
            
        for file in files:
            if file.lower().endswith(('.png', '.jpg', '.jpeg')):
                image_path = os.path.join(root, file)
                print(f"[INFO] Processing image {image_path} for '{name}'...")
                
                image = cv2.imread(image_path)
                if image is None:
                    continue
                    
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

                # Detect faces using Caffe SSD (or fallback to Haar)
                faces = []
                if os.path.exists(PROTOTXT_PATH) and os.path.exists(CAFFEMODEL_PATH):
                    detector = cv2.dnn.readNetFromCaffe(PROTOTXT_PATH, CAFFEMODEL_PATH)
                    (ih, iw) = image.shape[:2]
                    blob = cv2.dnn.blobFromImage(
                        cv2.resize(image, (300, 300)), 1.0, (300, 300),
                        (104.0, 177.0, 123.0), swapRB=False, crop=False
                    )
                    detector.setInput(blob)
                    detections = detector.forward()
                    for i in range(detections.shape[2]):
                        conf = detections[0, 0, i, 2]
                        if conf > 0.5:
                            box = detections[0, 0, i, 3:7] * np.array([iw, ih, iw, ih])
                            (x1, y1, x2, y2) = box.astype("int")
                            x1, y1 = max(0, x1), max(0, y1)
                            x2, y2 = min(iw, x2), min(ih, y2)
                            fw, fh = x2 - x1, y2 - y1
                            if fw > 20 and fh > 20:
                                faces.append((x1, y1, fw, fh))
                else:
                    # Fallback to Haar Cascade
                    haar = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
                    faces = haar.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))

                # Loop through all detected faces in the image
                for (x, y, w, h) in faces:
                    face_roi = image[y:y+h, x:x+w]
                    
                    if face_roi.shape[0] < 20 or face_roi.shape[1] < 20:
                        continue
                        
                    embedding = get_face_embedding(embedder, face_roi)
                    known_encodings.append(embedding)
                    known_names.append(name)

    # Serialize to disk
    print(f"[INFO] Serializing {len(known_encodings)} total encodings...")
    data = {"encodings": known_encodings, "names": known_names}
    
    with open(ENCODINGS_FILE, "wb") as f:
        pickle.dump(data, f)
        
    print(f"[SUCCESS] Encodings saved to {ENCODINGS_FILE}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Encode faces for face recognition")
    parser.add_argument("--user", type=str, default=None, help="Specific username folder to encode and append")
    args = parser.parse_args()
    
    encode_faces(target_user=args.user)
