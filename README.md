# Face Anti-Spoofing Authentication System

A biometric authentication project that combines password login, webcam-based liveness detection, and face recognition to reduce spoof attacks from printed photos and replayed screens.

This repository is organized as a portfolio-ready implementation of a secure login workflow built with FastAPI, PyTorch, OpenCV, and SQLite.

## Highlights

- Two-step authentication flow: password verification followed by live face verification.
- Anti-spoofing inference pipeline that combines a custom PyTorch CNN with OpenCV-based heuristic checks.
- Face enrollment workflow that captures live browser photos and converts them into reusable facial embeddings.
- SQLite-backed user registration and login.
- Dockerized setup for reproducible local deployment.
- Training utilities for preprocessing, model training, evaluation, and Kaggle notebook generation.

## How the System Works

1. A user registers with a username, name, password, and five live webcam captures.
2. The backend hashes the password and stores the user in SQLite.
3. The captured photos are encoded into 128-dimensional face embeddings and saved locally.
4. During login, the user first passes password verification.
5. A fresh webcam frame is then checked for:
   - face presence,
   - liveness (`real` vs `spoof`),
   - identity match against the enrolled embeddings.
6. Access is granted only when both liveness and identity checks succeed.

## Tech Stack

- Backend: FastAPI, Uvicorn, Jinja2
- Machine Learning: PyTorch, TorchVision
- Computer Vision: OpenCV, OpenFace embeddings, Pillow
- Data Science: NumPy, scikit-learn, matplotlib, seaborn
- Persistence: SQLite, Werkzeug password hashing
- Deployment: Docker, Docker Compose

## Repository Structure

```text
.
├── app.py                              # FastAPI app and authentication routes
├── database.py                         # SQLite user management
├── inference.py                        # Liveness + face recognition inference pipeline
├── liveness_model.pth                  # Trained anti-spoofing model weights
├── label_encoder.pickle                # Label mapping for inference
├── Dockerfile
├── docker-compose.yml
├── prepare_kaggle.py                   # Generates a Kaggle-ready dataset zip and notebook
├── train_on_kaggle.ipynb               # Notebook for GPU-based training
├── src/
│   ├── preprocess.py                   # Converts raw LCC_FASD into train/val/test splits
│   ├── dataset.py                      # Data loaders and class balancing logic
│   ├── model.py                        # CNN architectures
│   ├── train.py                        # Training and evaluation script
│   ├── check_data.py                   # Dataset inspection utility
│   └── face_recognition_module/
│       ├── encode_faces.py             # Face embedding generation
│       ├── dataset/                    # Local enrollment image storage
│       └── models/
│           └── openface.nn4.small2.v1.t7
├── templates/                          # HTML pages
└── static/                             # CSS assets
```

## Local Setup

### 1. Create and activate a virtual environment

```bash
python -m venv .venv
.venv\Scripts\activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the application

```bash
python app.py
```

Open http://127.0.0.1:8000 in your browser.

## Docker Setup

```bash
docker compose up --build
```

The service is exposed on port `8000`.

## Training Pipeline

The public repository does **not** include the full LCC_FASD dataset. To retrain the model, place the raw dataset in:

```text
dataset/LCC_FASD/
```

Expected split structure:

```text
dataset/LCC_FASD/
├── LCC_FASD_training/
├── LCC_FASD_development/
└── LCC_FASD_evaluation/
```

### Preprocess the dataset

```bash
python src/preprocess.py
```

This generates a processed dataset in:

```text
dataset/LCC_FASD_processed/
```

### Train the model

```bash
python src/train.py
```

The training script saves:

- `liveness_model.pth`
- `label_encoder.pickle`
- `training_history.png`
- `confusion_matrix_val.png`

### Prepare a Kaggle training package

```bash
python prepare_kaggle.py
```

This creates:

- `LCC_FASD_Kaggle_Dataset.zip`
- `train_on_kaggle.ipynb`

## Face Enrollment Flow

New users can register from the web interface. The app:

- stores the password securely as a hash,
- saves five captured images under `src/face_recognition_module/dataset/<username>/`,
- generates facial embeddings using `encode_faces.py`,
- reloads the inference engine so the user can log in immediately.

## Model Assets Included in This Repo

The repository includes the runtime model assets needed for local inference:

- `liveness_model.pth`
- `label_encoder.pickle`
- `face_detector/res10_300x300_ssd_iter_140000.caffemodel`
- `src/face_recognition_module/models/openface.nn4.small2.v1.t7`

The following are intentionally excluded from version control for privacy and repository size:

- raw and processed training datasets,
- registered face images,
- generated face-encoding database,
- local SQLite database,
- presentation/report files.

## Notes and Limitations

- Session state is currently kept in memory for simplicity.
- The app is designed as a project/demo implementation rather than a production-hardened identity platform.
- Webcam quality, lighting, and registration image clarity directly affect face recognition quality.

## Documentation

- See [PROJECT_DOCUMENTATION.md](PROJECT_DOCUMENTATION.md) for the technical project walkthrough.
- See [project_approach.md](project_approach.md) for development notes and training strategy details.
- See [MODEL_EVALUATION.md](MODEL_EVALUATION.md) for the latest model metrics and analysis.

## Governance and Maintenance

- Contribution process: [CONTRIBUTING.md](CONTRIBUTING.md)
- Security reporting policy: [SECURITY.md](SECURITY.md)
- Community standards: [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md)
- Release process: [RELEASE_CHECKLIST.md](RELEASE_CHECKLIST.md)
- License: [LICENSE](LICENSE)
