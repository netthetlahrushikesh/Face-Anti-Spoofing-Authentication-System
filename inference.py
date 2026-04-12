import os
import pickle

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from src.model import SimpleCNN, SimpleCNNLegacy, TransferResNet


BASE_DIR = os.path.dirname(os.path.abspath(__file__))

PROTOTXT_PATH = os.path.join(BASE_DIR, "face_detector", "deploy.prototxt")
CAFFEMODEL_PATH = os.path.join(BASE_DIR, "face_detector", "res10_300x300_ssd_iter_140000.caffemodel")

EMBEDDER_PATH = os.path.join(BASE_DIR, "src", "face_recognition_module", "models", "openface.nn4.small2.v1.t7")
ENCODINGS_FILE = os.path.join(BASE_DIR, "src", "face_recognition_module", "encoded_faces.pickle")

LIVENESS_MODEL_PATH = os.path.join(BASE_DIR, "liveness_model.pth")
LABEL_ENCODER_PATH = os.path.join(BASE_DIR, "label_encoder.pickle")

SUPPORTED_LIVENESS_LABELS = {"real", "spoof"}


class InferenceEngine:
    def __init__(self):
        print("[INFO] Initializing Inference Engine...")
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.face_detector = self._load_face_detector()
        self.embedder = cv2.dnn.readNetFromTorch(EMBEDDER_PATH)
        self._load_face_database()
        self.liveness_model, self.liveness_model_name, self.liveness_checkpoint_meta = self._load_liveness_model()
        self.liveness_model.eval()
        self.label_mapping = self._load_label_mapping()
        self.liveness_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    def _load_face_detector(self):
        if os.path.exists(PROTOTXT_PATH) and os.path.exists(CAFFEMODEL_PATH):
            print("[INFO] Loaded Caffe SSD face detector.")
            return cv2.dnn.readNetFromCaffe(PROTOTXT_PATH, CAFFEMODEL_PATH)

        print("[WARNING] Caffe SSD model files not found. Falling back to Haar Cascade.")
        return None

    def _load_face_database(self):
        if os.path.exists(ENCODINGS_FILE):
            with open(ENCODINGS_FILE, "rb") as f:
                data = pickle.load(f)
            self.known_encodings = [np.array(encoding) for encoding in data.get("encodings", [])]
            self.known_names = list(data.get("names", []))
            print(f"[INFO] Loaded {len(self.known_names)} face encodings.")
        else:
            self.known_encodings = []
            self.known_names = []
            print("[WARNING] No encoded faces found. Face recognition will fail until you run encode_faces.py")

        self.encodings_by_name = {}
        for name, encoding in zip(self.known_names, self.known_encodings):
            self.encodings_by_name.setdefault(name, []).append(encoding)

    def _load_liveness_model(self):
        if not os.path.exists(LIVENESS_MODEL_PATH):
            raise FileNotFoundError(f"Missing liveness checkpoint: {LIVENESS_MODEL_PATH}")

        checkpoint = torch.load(LIVENESS_MODEL_PATH, map_location=self.device)
        architecture, state_dict, metadata = self._unwrap_checkpoint(checkpoint)
        self._validate_state_dict_for_architecture(architecture, state_dict)

        if architecture == "resnet18":
            model = TransferResNet(num_classes=2, pretrained=False).to(self.device)
            model.load_state_dict(state_dict)
            print("[INFO] Loaded liveness model (TransferResNet).")
        elif architecture == "cnn_bn":
            model = SimpleCNN(num_classes=2).to(self.device)
            model.load_state_dict(state_dict)
            print("[INFO] Loaded liveness model (SimpleCNN with BatchNorm).")
        else:
            model = SimpleCNNLegacy(num_classes=2).to(self.device)
            model.load_state_dict(state_dict)
            print("[INFO] Loaded liveness model (SimpleCNN legacy).")
            architecture = "cnn_legacy"

        metadata["architecture"] = architecture
        print(f"[INFO] Liveness checkpoint source: {metadata['source_format']}")
        return model, architecture, metadata

    def _unwrap_checkpoint(self, checkpoint):
        metadata = {
            "source_format": "raw_state_dict",
            "class_names": None,
            "num_classes": None,
        }

        if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
            raw_arch = checkpoint.get("architecture") or checkpoint.get("model_type") or checkpoint.get("model_name")
            state_dict = checkpoint["state_dict"]
            architecture = self._normalize_architecture(raw_arch) or self._infer_architecture_from_state_dict(state_dict)
            metadata["source_format"] = "checkpoint_wrapper"
            metadata["class_names"] = self._normalize_checkpoint_class_names(checkpoint.get("class_names"))
            metadata["num_classes"] = checkpoint.get("num_classes")
        else:
            state_dict = checkpoint
            architecture = self._infer_architecture_from_state_dict(state_dict)

        return architecture, state_dict, metadata

    @staticmethod
    def _normalize_architecture(value):
        if not value:
            return None

        lowered = str(value).strip().lower()
        if lowered in {"resnet", "resnet18", "transferresnet"}:
            return "resnet18"
        if lowered in {"cnn", "simplecnn", "cnn_bn", "simplecnn_bn"}:
            return "cnn_bn"
        if lowered in {"legacy", "cnn_legacy", "simplecnnlegacy"}:
            return "cnn_legacy"
        return lowered

    @staticmethod
    def _infer_architecture_from_state_dict(state_dict):
        keys = list(state_dict.keys())
        if any(key.startswith("model.") for key in keys):
            return "resnet18"
        if any("running_mean" in key for key in keys):
            return "cnn_bn"
        return "cnn_legacy"

    @staticmethod
    def _normalize_checkpoint_class_names(class_names):
        if not class_names or not isinstance(class_names, (list, tuple)):
            return None
        return [str(name).strip().lower() for name in class_names]

    @staticmethod
    def _normalize_label_encoder(label_encoder):
        if not isinstance(label_encoder, dict) or not label_encoder:
            return None

        if all(isinstance(key, str) for key in label_encoder.keys()) and all(isinstance(value, int) for value in label_encoder.values()):
            return {int(value): str(key).strip().lower() for key, value in label_encoder.items()}

        normalized = {}
        for key, value in label_encoder.items():
            if isinstance(value, str):
                try:
                    normalized[int(key)] = value.strip().lower()
                except (TypeError, ValueError):
                    return None
            else:
                return None
        return normalized or None

    @staticmethod
    def _mapping_from_class_names(class_names):
        if not class_names:
            return None
        return {idx: label for idx, label in enumerate(class_names)}

    def _validate_state_dict_for_architecture(self, architecture, state_dict):
        keys = list(state_dict.keys())
        if not keys:
            raise RuntimeError("Liveness checkpoint is empty.")

        if architecture == "resnet18":
            if not any(key.startswith("model.conv1.") for key in keys):
                raise RuntimeError("Checkpoint claims resnet18, but its keys do not match TransferResNet.")
            return

        if architecture == "cnn_bn":
            if not any("running_mean" in key for key in keys):
                raise RuntimeError("Checkpoint claims cnn_bn, but BatchNorm statistics are missing.")
            return

        if architecture == "cnn_legacy":
            if any("running_mean" in key for key in keys):
                raise RuntimeError("Checkpoint claims cnn_legacy, but BatchNorm statistics were found.")
            if any(key.startswith("model.") for key in keys):
                raise RuntimeError("Checkpoint claims cnn_legacy, but ResNet-style keys were found.")
            return

        raise RuntimeError(f"Unsupported liveness architecture: {architecture}")

    def _validate_label_mapping(self, mapping):
        if not mapping:
            raise RuntimeError("Could not determine liveness label mapping.")

        normalized_labels = set(mapping.values())
        if normalized_labels != SUPPORTED_LIVENESS_LABELS:
            raise RuntimeError(
                f"Unsupported liveness labels: {sorted(normalized_labels)}. "
                f"Expected exactly {sorted(SUPPORTED_LIVENESS_LABELS)}."
            )

    def _load_label_mapping(self):
        checkpoint_mapping = self._mapping_from_class_names(self.liveness_checkpoint_meta.get("class_names"))

        file_mapping = None
        if os.path.exists(LABEL_ENCODER_PATH):
            with open(LABEL_ENCODER_PATH, "rb") as f:
                file_mapping = self._normalize_label_encoder(pickle.load(f))
            if file_mapping is None:
                raise RuntimeError("label_encoder.pickle exists but has an unsupported format.")
        else:
            print("[WARNING] label_encoder.pickle not found. Falling back to checkpoint metadata if available.")

        if checkpoint_mapping and file_mapping and checkpoint_mapping != file_mapping:
            print("[WARNING] label_encoder.pickle does not match checkpoint class_names. Using checkpoint metadata.")

        mapping = checkpoint_mapping or file_mapping
        self._validate_label_mapping(mapping)
        print(f"[INFO] Liveness labels mapped: {mapping}")
        return mapping

    def detect_faces(self, frame, confidence_threshold=0.5):
        if self.face_detector is not None:
            return self._detect_faces_ssd(frame, confidence_threshold)
        return self._detect_faces_haar(frame)

    def _detect_faces_ssd(self, frame, confidence_threshold=0.5):
        (height, width) = frame.shape[:2]
        blob = cv2.dnn.blobFromImage(
            cv2.resize(frame, (300, 300)),
            1.0,
            (300, 300),
            (104.0, 177.0, 123.0),
            swapRB=False,
            crop=False,
        )
        self.face_detector.setInput(blob)
        detections = self.face_detector.forward()

        faces = []
        for i in range(detections.shape[2]):
            confidence = detections[0, 0, i, 2]
            if confidence <= confidence_threshold:
                continue

            box = detections[0, 0, i, 3:7] * np.array([width, height, width, height])
            x1, y1, x2, y2 = box.astype("int")
            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(width, x2)
            y2 = min(height, y2)

            face_width = x2 - x1
            face_height = y2 - y1
            if face_width > 40 and face_height > 40:
                faces.append((x1, y1, face_width, face_height))

        return faces

    @staticmethod
    def _detect_faces_haar(frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        return cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))

    def check_liveness(self, face_roi):
        rgb = cv2.cvtColor(face_roi, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)
        input_tensor = self.liveness_transform(pil_img).unsqueeze(0).to(self.device)

        with torch.no_grad():
            outputs = self.liveness_model(input_tensor)
            probabilities = torch.nn.functional.softmax(outputs, dim=1)
            confidence, predicted_idx = torch.max(probabilities, 1)

        predicted_idx = predicted_idx.item()
        if predicted_idx not in self.label_mapping:
            raise RuntimeError(
                f"Predicted liveness class index {predicted_idx} is missing from the label mapping {self.label_mapping}."
            )

        label = self.label_mapping[predicted_idx]
        return label, confidence.item()

    def recognize_face(self, face_roi, threshold=0.65):
        if not self.known_encodings:
            return "Unknown (No DB)"

        vec = self._embed_face(face_roi)
        distances = [np.linalg.norm(vec - known_vec) for known_vec in self.known_encodings]
        if not distances:
            return "Unknown (No DB)"

        min_distance = min(distances)
        if min_distance < threshold:
            best_match_index = int(np.argmin(distances))
            return self.known_names[best_match_index]
        return "Unknown"

    def verify_claimed_face(self, face_roi, claimed_username, threshold=0.62):
        claimed_encodings = self.encodings_by_name.get(claimed_username)
        if not claimed_encodings:
            return False, None

        vec = self._embed_face(face_roi)
        distances = sorted(float(np.linalg.norm(vec - known_vec)) for known_vec in claimed_encodings)
        if not distances:
            return False, None

        top_k = min(3, len(distances))
        averaged_distance = float(sum(distances[:top_k]) / top_k)
        return averaged_distance < threshold, averaged_distance

    def _embed_face(self, face_roi):
        face_blob = cv2.dnn.blobFromImage(
            face_roi,
            1.0 / 255,
            (96, 96),
            (0, 0, 0),
            swapRB=True,
            crop=False,
        )
        self.embedder.setInput(face_blob)
        return self.embedder.forward().flatten()

    def process_frame(self, frame):
        faces = sorted(self.detect_faces(frame), key=lambda box: box[2] * box[3], reverse=True)
        results = []

        for (x, y, w, h) in faces:
            face_roi = frame[y:y + h, x:x + w]
            if face_roi.size == 0:
                continue

            liveness_label, liveness_conf = self.check_liveness(face_roi)

            is_spoof = False
            if liveness_label.lower() == "spoof":
                is_spoof = True
            elif liveness_conf < 0.60:
                is_spoof = True
                liveness_conf = 1.0 - liveness_conf

            if is_spoof:
                liveness_label = "spoof"

            identity = "Spoof Detected"
            if liveness_label.lower() == "real":
                identity = self.recognize_face(face_roi)

            results.append({
                "box": (x, y, w, h),
                "liveness": liveness_label,
                "liveness_conf": liveness_conf,
                "identity": identity,
            })

            color = (0, 255, 0) if liveness_label.lower() == "real" else (0, 0, 255)
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            text = f"{identity} ({liveness_label}: {liveness_conf:.2f})"
            cv2.putText(frame, text, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        return frame, results


if __name__ == "__main__":
    engine = InferenceEngine()
    print(
        f"[INFO] Engine loaded successfully with {engine.liveness_model_name}, "
        f"source={engine.liveness_checkpoint_meta['source_format']}, labels={engine.label_mapping}."
    )
