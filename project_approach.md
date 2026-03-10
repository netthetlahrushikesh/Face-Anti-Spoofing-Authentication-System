# Project Approach and Development Notes

## Objective

Build a portfolio-ready authentication system that combines password login, liveness detection, and face recognition in one workflow.

## Key Technical Decisions

### 1. Hybrid Anti-Spoofing Strategy

Instead of relying only on a CNN classifier, the project combines:

- a PyTorch liveness model,
- geometric and image-quality heuristics,
- facial embedding verification.

This hybrid approach improves robustness against common spoof patterns such as printed photos and replay attacks shown on phone screens.

### 2. Class-Imbalance Handling

The LCC_FASD dataset is heavily imbalanced, so the training pipeline uses:

- augmentation focused on the minority `real` class,
- `WeightedRandomSampler` during training,
- class-weighted loss to penalize errors on genuine users more heavily.

### 3. Portable Training Scripts

The training and preprocessing scripts were updated to use project-relative paths and CLI arguments so the repository can be cloned and reused on another machine without editing hardcoded local paths.

### 4. Runtime Enrollment Pipeline

The registration flow is designed to be self-contained:

- the user submits five live captures from the browser,
- the backend saves them locally,
- embeddings are generated immediately,
- the system reloads the inference engine after registration.

This removes the need for a separate manual enrollment step.

### 5. Public Repository Hygiene

For GitHub publishing, the repository excludes:

- datasets,
- user face images,
- embedding files,
- local databases,
- academic presentation/report exports.

The public repo keeps source code, runtime model files, documentation, and the Kaggle notebook, while avoiding private or oversized artifacts.

## Current Status

- Web application: complete
- Anti-spoofing inference: complete
- Face enrollment flow: complete
- Model training pipeline: complete
- Docker setup: complete
- Public GitHub cleanup: in progress
