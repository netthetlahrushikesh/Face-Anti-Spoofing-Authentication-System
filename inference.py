import os
import cv2
import torch
import pickle
import numpy as np
from PIL import Image
from torchvision import transforms

# Import the liveness model
from src.model import SimpleCNN

# ==========================================
# 1. PATHS AND INITIALIZATION
# ==========================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Face Detection (Haarcascade is faster for realtime than Caffe SSD, but we can swap later if needed)
CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
face_cascade = cv2.CascadeClassifier(CASCADE_PATH)

# Face Recognition (OpenFace DNN)
EMBEDDER_PATH = os.path.join(BASE_DIR, "src", "face_recognition_module", "models", "openface.nn4.small2.v1.t7")
ENCODINGS_FILE = os.path.join(BASE_DIR, "src", "face_recognition_module", "encoded_faces.pickle")

# Liveness Detection (PyTorch)
LIVENESS_MODEL_PATH = os.path.join(BASE_DIR, "liveness_model.pth")
LABEL_ENCODER_PATH = os.path.join(BASE_DIR, "label_encoder.pickle")


class InferenceEngine:
    def __init__(self):
        print("[INFO] Initializing Inference Engine...")
        
        # 1. Load Face Embedder
        self.embedder = cv2.dnn.readNetFromTorch(EMBEDDER_PATH)
        
        # 2. Load Registered Faces Database
        if os.path.exists(ENCODINGS_FILE):
            with open(ENCODINGS_FILE, "rb") as f:
                data = pickle.load(f)
                self.known_encodings = data["encodings"]
                self.known_names = data["names"]
            print(f"[INFO] Loaded {len(self.known_names)} face encodings.")
        else:
            self.known_encodings = []
            self.known_names = []
            print("[WARNING] No encoded faces found. Face recognition will fail until you run encode_faces.py")

        # 3. Load Liveness Model
        self.device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
        self.liveness_model = SimpleCNN(num_classes=2).to(self.device)
        self.liveness_model.load_state_dict(torch.load(LIVENESS_MODEL_PATH, map_location=self.device))
        self.liveness_model.eval()
        
        # 4. Load Label Encoder mapping (e.g. {0: 'Real', 1: 'Spoof'})
        with open(LABEL_ENCODER_PATH, "rb") as f:
            le = pickle.load(f)
            # Invert the dictionary so we can look up name by index
            self.label_mapping = {v: k for k, v in le.items()}
            print(f"[INFO] Liveness labels mapped: {self.label_mapping}")

        # 5. Liveness Image Transforms
        self.liveness_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

    def detect_faces(self, frame):
        """Returns a list of (x, y, w, h) bounding boxes."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))
        return faces

    def check_liveness(self, face_roi):
        """Passes the cropped face ROI through the PyTorch model."""
        # Convert OpenCV BGR to RGB PIL Image
        rgb = cv2.cvtColor(face_roi, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)
        
        # Preprocess for PyTorch
        input_tensor = self.liveness_transform(pil_img).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            outputs = self.liveness_model(input_tensor)
            # Get softmax probabilities
            probs = torch.nn.functional.softmax(outputs, dim=1)
            confidence, predicted_idx = torch.max(probs, 1)
            
        label = self.label_mapping[predicted_idx.item()]
        return label, confidence.item()

    def recognize_face(self, face_roi, threshold=0.65):
        """
        Generates 128-d embedding and compares against known database.
        Returns the recognized name or 'Unknown'.
        """
        if not self.known_encodings:
            return "Unknown (No DB)"

        # Resize face for OpenFace (96x96 strictly required)
        face_blob = cv2.dnn.blobFromImage(face_roi, 1.0 / 255, (96, 96), (0, 0, 0), swapRB=True, crop=False)
        self.embedder.setInput(face_blob)
        vec = self.embedder.forward().flatten()
        
        # Calculate Euclidean distances to all known faces
        distances = [np.linalg.norm(vec - known_vec) for known_vec in self.known_encodings]
        
        # Find the best match
        if not distances:
            return "Unknown (No DB)"
            
        min_distance = min(distances)
        if min_distance < threshold:
            best_match_index = np.argmin(distances)
            return self.known_names[best_match_index]
        
        return "Unknown"

    def process_frame(self, frame):
        """
        Runs the full pipeline on a single frame.
        Returns modified frame with bounding boxes and labels.
        """
        faces = self.detect_faces(frame)
        results = []

        for (x, y, w, h) in faces:
            # 1. Crop the tightly bounded face for Recognition (dnn requires tight crop)
            face_roi = frame[y:y+h, x:x+w]
            
            # 2. Extract a wider bounding box for Liveness (to catch phone bezels and screen glare)
            pad_x = int(w * 0.4)
            pad_y = int(h * 0.4)
            y1 = max(0, y - pad_y)
            y2 = min(frame.shape[0], y + h + pad_y)
            x1 = max(0, x - pad_x)
            x2 = min(frame.shape[1], x + w + pad_x)
            
            liveness_roi = frame[y1:y2, x1:x2]
            
            # Ensure ROI is valid
            if liveness_roi.size == 0 or face_roi.size == 0:
                continue
            
            # 3. Check Liveness on the expanded ROI
            liveness_label, liveness_conf = self.check_liveness(liveness_roi)
            
            # --- ALGORITHMIC SPOOF CHECKS ---
            # These catch attacks that the lightweight CNN misses
            
            gray_face = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY)
            gray_wide = cv2.cvtColor(liveness_roi, cv2.COLOR_BGR2GRAY)
            
            # Check 1: OVER-CONFIDENCE REJECTION
            # Real webcam faces have natural noise, lighting variation, and slight blur
            # that cause CNN confidence to land in the 85-97% range.
            # Photos/screens appear "too perfect" and hit 99%+. Flag that as suspicious.
            over_confident = (liveness_label.lower() == 'real' and liveness_conf > 0.97)
            
            # Check 2: STRAIGHT LINE DETECTION in expanded ROI
            # When someone holds a photo or phone, the expanded bounding box captures
            # the rectangular borders. Real face scenes don't have long straight lines.
            edges_wide = cv2.Canny(gray_wide, 50, 150)
            lines = cv2.HoughLinesP(edges_wide, 1, np.pi/180, threshold=50, 
                                     minLineLength=int(min(gray_wide.shape) * 0.3), 
                                     maxLineGap=10)
            has_straight_lines = lines is not None and len(lines) > 3
            
            # Check 3: Laplacian variance (too blurry = paper)
            fm = cv2.Laplacian(gray_face, cv2.CV_64F).var()
            
            is_spoof = False
            
            if liveness_label.lower() == 'spoof':
                is_spoof = True
            elif liveness_conf < 0.85:
                is_spoof = True
                liveness_conf = 1.0 - liveness_conf
            elif over_confident:
                # CNN is suspiciously confident — likely a photo/screen
                is_spoof = True
                liveness_conf = 0.95
            elif has_straight_lines:
                # Rectangular borders detected — photo or phone held up
                is_spoof = True
                liveness_conf = 0.95
            elif fm < 40.0:
                is_spoof = True
                liveness_conf = 0.95
                
            if is_spoof:
                liveness_label = 'spoof'
            
            # 4. Check Identity (Only if real, or regardless for debugging)
            identity = "Spoof Detected"
            if liveness_label.lower() == 'real':
                 identity = self.recognize_face(face_roi)
            
            results.append({
                "box": (x, y, w, h),
                "liveness": liveness_label,
                "liveness_conf": liveness_conf,
                "identity": identity
            })
            
            # Draw results on frame
            color = (0, 255, 0) if liveness_label.lower() == 'real' else (0, 0, 255)
            
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            
            text = f"{identity} ({liveness_label}: {liveness_conf:.2f})"
            cv2.putText(frame, text, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        return frame, results

# Simple test block:
if __name__ == "__main__":
    engine = InferenceEngine()
    print("[INFO] Engine loaded successfully. Ready for webcam stream.")
