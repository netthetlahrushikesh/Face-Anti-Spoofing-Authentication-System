# Project Documentation

## Overview

This project implements a secure login flow that combines three layers of verification:

1. password authentication,
2. liveness detection,
3. facial identity matching.

The goal is to reduce spoof attacks where an attacker attempts to log in using a printed photo or a replayed image/video on a phone screen.

## Core Components

### Web Application

The web application is built with FastAPI and server-rendered HTML templates.

- `app.py` exposes routes for registration, login, face verification, logout, and an optional video stream.
- `database.py` manages user storage in SQLite and hashes passwords with Werkzeug.
- `templates/` contains the login, registration, and protected home pages.
- `static/style.css` provides the frontend styling.

### Inference Engine

`inference.py` is the runtime AI pipeline.

It performs the following steps for each webcam frame:

1. Detect faces with an OpenCV Haar cascade.
2. Crop a tight face ROI for identity matching.
3. Crop a larger region around the face for liveness analysis.
4. Run the PyTorch anti-spoofing model on the expanded ROI.
5. Apply additional heuristic spoof checks:
   - reject suspiciously over-confident `real` predictions,
   - detect strong straight-line borders that often appear around phones or printed photos,
   - reject overly blurry faces using Laplacian variance.
6. If the face is classified as `real`, generate a 128-dimensional embedding using the OpenFace model and compare it to enrolled embeddings with Euclidean distance.

## Registration Flow

When a user registers:

1. the browser captures five webcam images,
2. the backend stores the user in SQLite,
3. the images are saved into `src/face_recognition_module/dataset/<username>/`,
4. `encode_faces.py --user <username>` converts the images into embeddings,
5. the inference engine reloads so the user can log in immediately.

If face encoding fails, the registration route rolls back the database entry to avoid creating a broken account.

## Login Flow

The login flow is intentionally split into two stages:

1. **Credential check**: username and password are verified.
2. **Live face verification**: a fresh webcam frame is checked for both liveness and identity.

A session is created only when both checks pass.

## Training Pipeline

The anti-spoofing model is trained using the LCC_FASD dataset.

### Preprocessing

`src/preprocess.py`:

- resizes images to `224 x 224`,
- augments the `real` training class,
- preserves separate `train`, `val`, and `test` splits.

### Data Loading

`src/dataset.py`:

- loads processed images with `ImageFolder`,
- applies augmentation for training,
- uses `WeightedRandomSampler` to reduce class imbalance.

### Model Training

`src/train.py`:

- trains the `SimpleCNN` model from `src/model.py`,
- applies class-weighted cross entropy,
- saves the trained weights, label encoder, history plot, and confusion matrix.

### Kaggle Support

`prepare_kaggle.py` creates:

- a zip archive of the processed dataset,
- a Kaggle notebook for GPU-based training.

## Deployment

The project supports Docker-based local deployment through `Dockerfile` and `docker-compose.yml`.

The compose setup persists:

- `users.db`,
- registered face images,
- generated face embeddings.

## Privacy and Repository Publishing Notes

For a public portfolio repository, the following are excluded from version control:

- raw and processed datasets,
- local face images used for enrollment,
- generated face embedding database,
- local SQLite database,
- presentation and report files.

This keeps the repository lightweight and avoids publishing private biometric data.
