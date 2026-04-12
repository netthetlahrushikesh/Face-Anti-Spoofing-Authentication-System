# M.Sc. Thesis Master Draft

## Title Page

**NETTHETLA HRUSHIKESH**  
**Registration No.: 2024026367**  
**CHINTA SAIDEEP**  
**Registration No.: 2024010598**

School of Science  
GITAM Deemed to be University  
Hyderabad Campus

**M.Sc. Data Science**  
**2026**

**Title of the Project**  
**LiveAuth: A Face Anti-Spoofing Authentication System Using Deep Learning and Facial Embeddings**

## Submission Page

**LiveAuth: A Face Anti-Spoofing Authentication System Using Deep Learning and Facial Embeddings**

**A dissertation submitted by**  
**NETTHETLA HRUSHIKESH**  
**Admission Number:** 2024026367  
**CHINTA SAIDEEP**  
**Admission Number:** 2024010598

Submitted in partial fulfilment of the requirements for the degree of Master of Science in Data Science at GITAM Deemed to be University.

**Under the guidance of**  
**Sasivardhan Thota (GSS - Department of Mathematics)**  
School of Science  
GITAM Deemed to be University  
Rudraram, Hyderabad Campus  
April 2026

## Declaration and Approval

### Declaration

We certify that this dissertation or major project is our own original work and has not been previously submitted or approved for the award of a degree at this or any other university. To the best of our knowledge, it does not include any material authored or published by others except where appropriate citations and references are provided.

This dissertation may not be reproduced in any form without prior authorization from the author and GITAM University.

**Student 1 Name:** NETTHETLA HRUSHIKESH  
**Signature:** __________  
**Date:** __________

**Student 2 Name:** CHINTA SAIDEEP  
**Signature:** __________  
**Date:** __________

### Approval

The dissertation of **NETTHETLA HRUSHIKESH** and **CHINTA SAIDEEP** was reviewed and approved for examination by the following:

- **Sasivardhan Thota (GSS - Department of Mathematics)**, Supervisor, School of Science, GITAM University, Hyderabad Campus
- **External Expert**
- **Principal**, School of Science, GITAM University

## Acknowledgements

We would like to express our sincere gratitude to our project supervisor, **Sasivardhan Thota (GSS - Department of Mathematics)**, for the guidance, encouragement, and constructive feedback provided throughout the course of this work. Their support was instrumental in shaping the technical direction, academic rigor, and final form of this project.

We extend our heartfelt thanks to **Dr. M. Reza**, Principal, School of Science, GITAM University, Hyderabad, for fostering an academic environment that promotes research, discipline, and innovation. We are equally grateful to **Dr. Abhijit Patil** for his valuable suggestions, timely support, and encouragement during the completion of this project.

We also thank the faculty members of the M.Sc. Data Science programme for providing the academic foundation required to undertake this work. Their teaching in statistics, machine learning, deep learning, computer vision, and research methodology greatly contributed to the development of this project.

We would like to acknowledge our friends and classmates for their discussions, suggestions, and encouragement during testing, debugging, and documentation. Their support made the project journey more meaningful and manageable.

Finally, we express our deepest gratitude to our families for their patience, continuous motivation, and unwavering belief in us. Their encouragement has been the greatest source of strength throughout our academic journey.

**NETTHETLA HRUSHIKESH**  
**CHINTA SAIDEEP**  
M.Sc. Data Science  
School of Science, GITAM University, Hyderabad

## Abstract

Face-based authentication systems are increasingly used in digital platforms because of their convenience and contactless nature. However, conventional face recognition systems remain vulnerable to presentation attacks such as printed photographs, screen replays, and other spoofing attempts. These threats can significantly reduce the trustworthiness of biometric systems when they are used in access control or identity verification applications. The present work addresses this challenge by designing and implementing **LiveAuth**, a multi-stage authentication system that integrates password verification, face anti-spoofing, and facial identity matching into a unified web-based solution.

The proposed system is developed using **FastAPI**, **PyTorch**, **OpenCV**, **SQLite**, and browser-based image capture. For liveness detection, the system employs a **TransferResNet based on ResNet-18** trained on the **Large Crowd-Collected Facial Anti-Spoofing Dataset (LCC_FASD)**. To improve training robustness, the study applies targeted augmentation to the genuine class, class-weighted loss, weighted random sampling, label smoothing, learning rate scheduling, and early stopping. Face localization is performed using a pre-trained **Caffe SSD face detector**, while identity verification is achieved through **OpenFace-based facial embeddings** with distance-based comparison against enrolled user samples.

The developed authentication workflow includes two main stages. First, the user is validated through username and password. Second, a live face verification stage captures multiple browser frames, evaluates liveness, and confirms identity against enrolled facial embeddings. During registration, the system stores only validated live face captures, thereby improving the quality of enrolled data and reducing the probability of weak or non-live enrollment. The final trained model achieved **97.01% validation accuracy** on the processed validation split, with strong spoof detection performance and satisfactory genuine-user acceptance under controlled conditions.

The project demonstrates that combining transfer learning, face embeddings, and a layered authentication workflow can significantly strengthen browser-based face authentication systems against common spoofing attempts. At the same time, the practical deployment phase revealed important limitations related to lighting variation, mobile camera diversity, and network-dependent frame transmission. The study concludes that anti-spoofing performance can be improved further through larger datasets, more diverse capture conditions, and multimodal or temporal liveness modeling.

## Table of Contents

The following chapter sequence follows the thesis template:

1. Introduction  
2. Literature Review  
3. Methodology  
4. System Design and Architecture  
5. System Development, Testing and Validation  
6. Discussion of Results  
7. Conclusions, Recommendations and Future Work  
References  
Appendix

## List of Tables

- Table 2.1 Comparative summary of selected literature on face anti-spoofing
- Table 3.1 Software and hardware environment used in the project
- Table 3.2 Training configuration of the anti-spoofing model
- Table 5.1 Validation confusion matrix of the final liveness model
- Table 5.2 Summary of system modules and their functions
- Table 6.1 Strengths and limitations observed during deployment

## List of Figures

- Figure 1.1 Conceptual workflow of the proposed authentication system
- Figure 4.1 Overall system architecture of LiveAuth
- Figure 4.2 Registration workflow
- Figure 4.3 Login and live verification workflow
- Figure 5.1 Training and validation history of the liveness model
- Figure 5.2 Confusion matrix of the final validation run
- Figure 5.3 Login interface of the developed web application
- Figure 5.4 Registration interface of the developed web application

## List of Abbreviations

| Abbreviation | Expansion |
|---|---|
| AI | Artificial Intelligence |
| API | Application Programming Interface |
| CNN | Convolutional Neural Network |
| FAS | Face Anti-Spoofing |
| FPS | Frames Per Second |
| GPU | Graphics Processing Unit |
| HTTP | Hypertext Transfer Protocol |
| JSON | JavaScript Object Notation |
| LCC_FASD | Large Crowd-Collected Facial Anti-Spoofing Dataset |
| PAD | Presentation Attack Detection |
| ReLU | Rectified Linear Unit |
| ROI | Region of Interest |
| RPPG | Remote Photoplethysmography |
| SSD | Single Shot MultiBox Detector |
| UI | User Interface |
| UVicorn | ASGI server used to run FastAPI |

# 1 Introduction

## 1.1 Background

Biometric authentication has become an important component of secure access control in contemporary digital systems. Among the available biometric modalities, facial authentication is widely adopted because it is contactless, intuitive, and easy to integrate into web and mobile applications. Despite these advantages, face-based authentication systems remain vulnerable to **presentation attacks**, in which an attacker attempts to deceive the system using a printed photograph, a digital display, or a replayed video of a legitimate user. These attacks are practical, inexpensive, and often effective when authentication systems rely solely on facial appearance matching.

Face anti-spoofing has therefore emerged as a critical research area within computer vision and biometric security. The goal of anti-spoofing is to distinguish a live face from an artificial representation of a face. Earlier approaches relied heavily on handcrafted texture features and simple image heuristics, but these methods often struggled when attack conditions changed. More recent deep learning approaches have substantially improved the ability of systems to capture subtle discriminative patterns related to skin texture, reflectance, depth cues, and presentation artifacts [Yu et al., 2023].

At the application level, secure authentication requires more than liveness detection alone. In realistic scenarios, a strong authentication framework should validate user credentials, verify identity, and detect spoofing attempts within a coherent workflow. This dissertation presents **LiveAuth**, a web-based face anti-spoofing authentication system that combines password verification, live face analysis, and facial identity matching in order to increase resistance to spoofing attacks while preserving user convenience.

## 1.2 Problem Statement

Conventional face recognition systems can incorrectly authenticate users when presented with photographs or screen-based replays instead of genuine live faces. Such vulnerabilities reduce the practical reliability of biometric systems and create security risks in real-world deployments. In addition, many student-level or prototype biometric systems are implemented as isolated modules rather than as complete authentication pipelines, which limits their usefulness in real applications.

The key problem addressed in this work is the design and implementation of an integrated authentication system capable of:

- verifying username and password credentials,
- detecting whether the observed face is live or spoofed,
- confirming whether the live face belongs to the claimed user, and
- operating within the constraints of browser-based capture and lightweight deployment.

## 1.3 Research Objectives

The objectives of this project are:

1. To design and implement a secure multi-stage authentication system that combines password verification, liveness detection, and facial identity matching.
2. To train a deep learning model for binary liveness classification using the LCC_FASD dataset.
3. To improve model robustness through preprocessing, targeted augmentation, class balancing, and transfer learning.
4. To develop a browser-based registration and verification workflow for real-time user interaction.
5. To evaluate the effectiveness of the proposed model and system using validation metrics and deployment observations.

## 1.4 Research Questions

This dissertation is guided by the following research questions:

1. Can a transfer-learning-based anti-spoofing model provide strong validation performance on the LCC_FASD dataset?
2. How effectively can a browser-based authentication system integrate password verification, liveness detection, and identity matching in one workflow?
3. What practical challenges arise when deploying face anti-spoofing for real-time use on mobile and web environments?
4. To what extent do preprocessing and training strategies improve resistance to class imbalance and spoof detection errors?

## 1.5 Justification

The justification for this study is both academic and practical. From a research perspective, face anti-spoofing is an active and relevant area within computer vision, deep learning, and biometric security. From an application perspective, there is a clear need for authentication systems that do not rely solely on face similarity but instead incorporate live-face verification as a protective layer against presentation attacks.

This project is also justified by its educational value. It integrates multiple domains taught in the M.Sc. Data Science programme, including machine learning, deep learning, computer vision, web development, system integration, and evaluation methodology. The project therefore serves as an applied demonstration of data science skills in a security-oriented problem domain.

## 1.6 Scope

The scope of this work includes:

- implementation of a web-based face authentication application,
- training of a binary anti-spoofing classifier using the LCC_FASD dataset,
- user registration with live facial enrollment,
- password-based login followed by live face verification,
- facial embedding generation and identity matching for enrolled users,
- controlled evaluation of the liveness model using validation results.

The scope does not include:

- multimodal biometrics such as fingerprint, iris, or voice,
- production-grade distributed deployment,
- large-scale user management beyond local experimental use,
- comprehensive demographic fairness testing,
- dedicated hardware sensors such as infrared or depth cameras.

## 1.7 Limitations

This study has several limitations. First, the anti-spoofing model is trained on a single benchmark dataset, which may not fully capture the diversity of real-world devices, lighting conditions, and attack types. Second, identity verification relies on a relatively small number of enrolled face images per user, which can affect matching stability when pose and illumination vary significantly. Third, browser-based image capture introduces practical constraints such as compression artifacts, camera quality differences, and network latency. Finally, the deployed system focuses on RGB imagery and does not incorporate temporal physiological signals, infrared cues, or depth information, all of which could further improve spoof detection.

# 2 Literature Review

## 2.1 Overview of Face Anti-Spoofing Research

Face anti-spoofing, also referred to as **presentation attack detection**, aims to prevent biometric systems from accepting fake representations of a face. According to the survey by Yu et al. [2023], the field has evolved from handcrafted texture methods to deep learning approaches that learn discriminative representations directly from large-scale datasets. The survey highlights that modern anti-spoofing systems increasingly emphasize domain generalization, auxiliary supervision, and multimodal sensing to improve robustness.

The present project aligns with this modern perspective by adopting a deep learning approach for liveness classification and integrating it with a practical authentication workflow.

## 2.2 Study 1: Deep Models for Face Anti-Spoofing

Liu et al. [2018] proposed a deep learning framework for face anti-spoofing using auxiliary supervision such as depth estimation and remote photoplethysmography signals. Their work demonstrated that binary live-versus-spoof labels alone may be insufficient, and that richer supervisory cues can improve spoof detection performance. This study is important because it shows that anti-spoofing is not purely a texture-classification problem; rather, it benefits from learning cues linked to physical properties of real faces.

Although the current project uses binary supervision instead of auxiliary supervision, the work of Liu et al. [2018] informed the understanding that stronger supervision and temporal modeling represent valuable future directions.

## 2.3 Study 2: Central Difference Convolutional Networks

Yu et al. [2020] introduced **Central Difference Convolutional Networks (CDCN)** for face anti-spoofing, arguing that conventional convolution operators may overlook the fine-grained local patterns necessary to distinguish real faces from spoof artifacts. Their study showed that specialized architectures designed for anti-spoofing can outperform generic convolutional designs in benchmark settings.

This literature is relevant because it highlights the trade-off between using a specialized anti-spoofing architecture and using a more accessible transfer learning backbone. In the present work, **ResNet-18 transfer learning** was selected to balance implementation simplicity, training efficiency, and accuracy in a student project environment.

## 2.4 Study 3: Datasets and Benchmarking

Benchmark datasets play a central role in face anti-spoofing research because the generalization ability of a model strongly depends on the diversity of attack conditions represented during training. Timoshenko et al. [2019] introduced the **Large Crowd-Collected Facial Anti-Spoofing Dataset (LCC_FASD)**, which provides a large collection of spoof and genuine samples. The dataset is useful for practical experimentation because it contains significant class imbalance and varied acquisition conditions, thereby reflecting some of the challenges encountered in real deployment.

The present project uses LCC_FASD as the primary training and validation dataset. The data preparation pipeline was designed specifically to address the imbalance between spoof and real samples.

## 2.5 Study 4: Face Embedding Models for Identity Verification

For facial identity verification, compact embedding models are widely used because they map facial images to vectors in which Euclidean distance approximates identity similarity. Schroff et al. [2015] introduced **FaceNet**, which established the use of embedding learning with metric-based comparison for face recognition. Amos et al. [2016] later presented **OpenFace**, an open-source face recognition library that made deep facial embeddings more accessible for research and lightweight applications.

The current project employs OpenFace-based embeddings for identity matching because they are computationally lightweight and suitable for local deployment. This choice supports the goal of creating an end-to-end system that remains practical on modest hardware.

## 2.6 Study 5: Deep Residual Networks and Transfer Learning

He et al. [2016] introduced **Residual Networks (ResNets)**, which addressed the degradation problem in deep neural networks by learning residual mappings. ResNet architectures quickly became standard backbones in computer vision tasks due to their strong representation capacity and stable optimization behavior. In the context of this project, ResNet-18 was used as a transfer learning backbone for liveness detection because pre-trained residual features can capture edges, textures, and object structures more effectively than training a shallow model from scratch.

This literature supports the transition from a custom lightweight CNN to a transfer-learning-based model in the final version of the project.

## 2.7 Comparative Summary of Literature

**Table 2.1 Comparative summary of selected literature on face anti-spoofing**

| Study | Main Contribution | Relevance to Present Work |
|---|---|---|
| Liu et al. [2018] | Auxiliary supervision using depth and physiological cues | Shows the value of richer supervision and temporal information |
| Timoshenko et al. [2019] | Large crowd-collected anti-spoofing dataset | Provides the benchmark dataset used in this project |
| Yu et al. [2020] | CDCN for anti-spoofing | Demonstrates the benefit of specialized anti-spoofing architectures |
| Yu et al. [2023] | Survey of deep learning face anti-spoofing methods | Frames the broader research landscape and motivates deep learning choices |
| Schroff et al. [2015] | Face embedding learning through FaceNet | Establishes metric-based identity verification |
| Amos et al. [2016] | OpenFace implementation of deep face recognition | Supports practical embedding-based identity matching |
| He et al. [2016] | Deep residual learning | Justifies the use of ResNet-18 transfer learning |

## 2.8 Research Gap

A review of the literature indicates that many high-performing anti-spoofing methods are evaluated primarily as standalone classifiers rather than as integrated authentication systems. There is therefore a practical gap between benchmark anti-spoofing models and deployable end-to-end authentication applications. This project addresses that gap by combining password verification, liveness detection, and identity verification within a single web-based system.

# 3 Methodology

## 3.1 Development Methodology

The project followed an iterative design and implementation methodology consisting of data preparation, model development, system integration, testing, and refinement. This approach was appropriate because the work involved both machine learning experimentation and application-level system engineering.

### 3.1.1 Phase 1: Problem Definition and Requirement Analysis

In the first phase, the project problem was defined as the need for a secure browser-based authentication system capable of rejecting spoof attacks while still recognizing genuine enrolled users. Functional requirements included registration, password-based login, live face verification, and identity matching. Non-functional requirements included lightweight deployment, browser compatibility, acceptable response time, and robustness to common spoof attempts.

### 3.1.2 Phase 2: Dataset Preparation and Model Development

The anti-spoofing component was trained using the LCC_FASD dataset. The preprocessing stage resized images to **224 x 224** and applied **targeted augmentation only to the real class** to reduce class imbalance. Specifically, the preprocessing pipeline expanded the real training set by generating flipped, rotated, brightness-adjusted, and slightly blurred variants. According to the project preprocessing notes, the real class increased from **1,223 raw images** to approximately **4,892 processed images**, while the spoof class remained at **7,076 images** in the training partition.

During training, online augmentation was applied through random horizontal flipping, random rotation up to 15 degrees, and color jitter. To further address class imbalance, the system used:

- **WeightedRandomSampler** for balanced sampling during training,
- **class-weighted cross-entropy loss**,
- **label smoothing of 0.1**,
- **ReduceLROnPlateau** learning rate scheduling, and
- **early stopping** with a patience value of 7 epochs.

### 3.1.3 Phase 3: System Design and Integration

The next phase focused on system integration. The project was implemented as a FastAPI application with server-rendered templates for registration, login, and post-authentication views. SQLite was used to store user credentials, while enrolled face images were stored locally and converted into reusable embeddings. The trained liveness model was integrated into the inference engine together with face detection and identity matching components.

### 3.1.4 Phase 4: Testing and Refinement

The system was tested locally and through mobile browser access. During this phase, practical issues such as oversized frame uploads, unstable public tunnels, and fluctuating liveness predictions under mobile camera conditions were observed and addressed through compression, threshold tuning, and improved frontend behavior.

## 3.2 Software and Hardware Environment

**Table 3.1 Software and hardware environment used in the project**

| Category | Details |
|---|---|
| Programming Language | Python |
| Backend Framework | FastAPI |
| Deep Learning Framework | PyTorch and TorchVision |
| Computer Vision Libraries | OpenCV, Pillow |
| Frontend | HTML, CSS, JavaScript |
| Database | SQLite |
| Password Security | Werkzeug password hashing |
| Face Embedding Engine | OpenFace |
| Face Detection | Caffe SSD face detector |
| Model Backbone | TransferResNet based on ResNet-18 |
| Development Environment | Windows with Python virtual environment |
| Deployment Style | Local server with temporary HTTPS tunneling for mobile testing |

## 3.3 Proposed System Workflow

The proposed workflow is shown conceptually in **Figure 1.1**.

**Figure 1.1 Conceptual workflow of the proposed authentication system**  
User Registration -> Live Face Enrollment -> Face Embedding Generation -> User Login -> Password Verification -> Multi-frame Face Capture -> Liveness Detection -> Identity Matching -> Session Creation

The main operational sequence is as follows:

1. The user registers with name, username, password, and five browser-captured face images.
2. The backend verifies that a sufficient number of those captures represent a live face.
3. Valid enrollment images are stored locally and converted into OpenFace embeddings.
4. At login, the user first passes credential verification.
5. Multiple live browser frames are captured.
6. Each frame is processed for face detection, liveness classification, and identity verification.
7. Access is granted only if live-face and identity conditions are satisfied.

## 3.4 Model Architecture

The project supports multiple model variants, including a legacy CNN, a CNN with batch normalization, and a transfer-learning model based on **ResNet-18**. The final runtime version uses **TransferResNet**, which loads ImageNet-derived residual features and replaces the final classification layer with a dropout and linear classification head for two classes: **real** and **spoof**.

This design was selected because it provides a better trade-off between feature richness and implementation effort compared with training a deeper anti-spoofing architecture from scratch.

## 3.5 Identity Verification Strategy

Identity verification is performed independently from liveness detection. Once a face is classified as sufficiently live, the face region is converted into a 128-dimensional embedding using the OpenFace model. The generated vector is compared with the enrolled vectors of the claimed user using Euclidean distance. To reduce instability from any single enrollment image, the final match decision is based on the average of the **top three closest claimant embeddings**.

## 3.6 Training Configuration

**Table 3.2 Training configuration of the anti-spoofing model**

| Parameter | Value |
|---|---|
| Input Size | 224 x 224 |
| Model Type | ResNet-18 transfer learning |
| Classes | Real, Spoof |
| Optimizer | Adam |
| Initial Learning Rate | 0.001 |
| Scheduler | ReduceLROnPlateau |
| Early Stopping Patience | 7 |
| Loss Function | CrossEntropyLoss with class weights and label smoothing |
| Batch Size | 32 in training script, 64 in Kaggle notebook configuration |
| Data Balancing | WeightedRandomSampler |

# 4 System Design and Architecture

## 4.1 Overall System Architecture

The overall architecture of LiveAuth consists of five major layers:

1. **Presentation Layer:** Browser-based interfaces for registration, login, and authenticated user view.
2. **Application Layer:** FastAPI routes for account creation, login, face verification, logout, and session management.
3. **Inference Layer:** Face detection, liveness classification, and identity verification pipeline.
4. **Data Layer:** SQLite database for user credentials and file-based storage for enrolled face images and embeddings.
5. **Model Layer:** Trained anti-spoofing model, face detector, and OpenFace embedding model.

**Figure 4.1 Overall system architecture of LiveAuth**  
Browser UI -> FastAPI Server -> Authentication Controller -> Inference Engine -> SQLite Database / Face Image Store / Embedding Store / Trained Model Assets

## 4.2 Registration Architecture

During registration, the frontend captures five facial images using the device camera. These images are compressed into manageable payload sizes before being transmitted to the server. The backend then performs preliminary liveness validation on each capture. Only images meeting minimum live-face requirements are retained for enrollment. The validated images are stored under a user-specific folder, and a face encoding script generates the embedding database entries required for later identity verification.

**Figure 4.2 Registration workflow**  
User Input -> Browser Capture -> Payload Compression -> Backend Validation -> User Record Creation -> Image Storage -> Embedding Generation -> Engine Reload

## 4.3 Login and Live Verification Architecture

The login process is intentionally divided into two stages. First, credentials are validated against hashed passwords stored in SQLite. Once the credential stage succeeds, the user proceeds to the face scan stage. Each incoming frame is passed through:

- face detection,
- face cropping,
- liveness classification,
- claimant-based identity verification.

The final session is created only when the frame satisfies the live-face and identity criteria.

**Figure 4.3 Login and live verification workflow**  
Credential Check -> Multi-frame Face Capture -> Face Detection -> Liveness Prediction -> Embedding Match -> Session Creation

## 4.4 Security-Oriented Design Choices

Several design choices were introduced to improve security:

- password hashing using Werkzeug,
- separation of credential verification from liveness verification,
- storage of only validated enrollment images,
- claimant-only face verification instead of global best-match identification,
- threshold-based handling of unstable liveness predictions,
- metadata-validated model loading to prevent accidental mismatch between checkpoint and labels.

# 5 System Development, Testing and Validation

## 5.1 System Development

The backend of the system was developed in Python using FastAPI. The principal application file manages routes for registration, login, face verification, logout, and optional webcam streaming. Jinja2 templates are used to render the web pages, while JavaScript is employed on the client side for camera access, frame capture, request handling, and user interaction.

The anti-spoofing inference engine was implemented as a modular Python component that:

- loads the trained liveness checkpoint,
- validates checkpoint architecture and label mappings,
- detects faces using a pre-trained Caffe SSD detector,
- evaluates liveness on face regions,
- generates embeddings for identity matching.

The project also includes helper scripts for:

- preprocessing the raw dataset,
- training the liveness model,
- packaging data for Kaggle-based training,
- encoding newly enrolled faces,
- validating liveness model assets before deployment.

## 5.2 Testing Strategy

Testing was carried out at two levels:

1. **Model validation**, using the processed validation split of the LCC_FASD dataset.
2. **System validation**, through interactive testing on desktop and mobile browsers.

Model validation focused on classification accuracy and confusion matrix analysis. System validation focused on correct authentication flow, resistance to spoof attempts, responsiveness of browser-based capture, and user enrollment reliability.

## 5.3 Validation Results of the Liveness Model

The final Kaggle-based training run of the ResNet-18 transfer learning model achieved **97.01% validation accuracy**. The confusion matrix reported in project evaluation notes is:

**Table 5.1 Validation confusion matrix of the final liveness model**

| Actual Class | Predicted Real | Predicted Spoof |
|---|---:|---:|
| Real | 356 | 49 |
| Spoof | 39 | 2504 |

From these values, the following observations can be made:

- Overall validation accuracy = **97.01%**
- Real-class precision = **90.13%**
- Real-class recall = **87.90%**
- Spoof-class precision = **98.08%**
- Spoof-class recall = **98.47%**
- Macro F1-score = **93.64%**

These results indicate that the model is particularly strong at rejecting spoof samples, while still maintaining acceptable genuine-user recognition on the validation split.

## 5.4 Training Behavior

Project training analysis indicates that the learning rate scheduler reduced the learning rate when validation loss plateaued, while early stopping terminated training before overfitting became severe. This reflects a stable optimization process in which the model converged efficiently while preserving generalization.

**Figure 5.1 Training and validation history of the liveness model**  
Suggested caption: Training and validation loss curves with automatic learning-rate reduction and early stopping.

**Figure 5.2 Confusion matrix of the final validation run**  
Suggested caption: Confusion matrix showing strong spoof rejection and acceptable genuine-user recognition on the validation dataset.

## 5.5 Functional Validation of the Integrated System

The integrated system successfully demonstrated the following functional capabilities:

- user registration with password and face enrollment,
- secure password storage in SQLite,
- generation and storage of facial embeddings,
- live face verification after credential validation,
- claimant-based identity matching,
- successful browser-based deployment on desktop and mobile devices through temporary HTTPS tunneling.

**Table 5.2 Summary of system modules and their functions**

| Module | Function |
|---|---|
| `app.py` | Route handling and authentication workflow |
| `database.py` | User storage and password verification |
| `inference.py` | Face detection, liveness detection, and identity verification |
| `src/train.py` | Model training and metric generation |
| `src/preprocess.py` | Dataset preparation and augmentation |
| `src/face_recognition_module/encode_faces.py` | Facial embedding generation |
| `templates/` and `static/` | User interface and client-side interaction |

## 5.6 Interface Validation

The system includes a registration page, a login page, and a post-authentication home screen. The registration page collects personal details and captures multiple enrollment images. The login page validates credentials and initiates live face verification. The home page confirms successful authentication. The interface was refined to support mobile access through secure HTTPS tunneling and compressed frame transmission.

**Figure 5.3 Login interface of the developed web application**  
Suggested caption: Login interface showing the two-stage authentication flow with credential verification followed by face scan.

**Figure 5.4 Registration interface of the developed web application**  
Suggested caption: Registration interface used to capture multiple facial enrollment images.

# 6 Discussion of Results

## 6.1 Interpretation of Results

The obtained validation accuracy of 97.01% demonstrates that the trained ResNet-18 model is capable of learning discriminative features for the live-versus-spoof task on the processed LCC_FASD dataset. The confusion matrix shows that spoof detection performance is particularly strong, with very high spoof recall. This is desirable for a security-oriented system because it reduces the likelihood that attack samples will be accepted as genuine.

The real-class recall of 87.90% suggests that although the system performs well overall, some genuine samples are still rejected. This reflects a common trade-off in biometric security: improving resistance to attacks can also increase the risk of rejecting legitimate users. For this reason, the integrated system incorporates multi-frame interaction and threshold tuning to reduce user frustration during real use.

## 6.2 Strengths of the Proposed System

The proposed system has several strengths:

- It integrates authentication layers instead of treating anti-spoofing as an isolated classifier.
- It combines deep learning with embedding-based identity verification in a practical web application.
- It uses transfer learning to achieve strong validation performance without requiring extremely large computational resources.
- It enforces live enrollment, which improves the consistency of stored user data.
- It introduces model-asset validation, reducing deployment errors caused by mismatched checkpoints or label encoders.

## 6.3 Practical Deployment Observations

During deployment and mobile testing, several practical issues were observed:

- temporary public tunnel links were unstable and required rotation,
- network upload latency affected frame delivery,
- mobile camera lighting and pose variation caused fluctuation in liveness confidence,
- some real frames were occasionally labeled as spoof under challenging mobile conditions,
- compressed browser frames sometimes affected the stability of liveness prediction.

These observations highlight the distinction between benchmark performance and real-world deployment behavior. A model may perform strongly on validation data while still requiring calibration and engineering improvements for robust field use.

## 6.4 Limitations of the Current Solution

Despite its contributions, the present system remains a prototype-level implementation. Its main limitations include:

- dependence on RGB imagery only,
- absence of explicit temporal or physiological liveness modeling,
- lack of large-scale user testing,
- limited fairness analysis across demographics and device types,
- sensitivity to capture quality and tunnel reliability during remote testing.

**Table 6.1 Strengths and limitations observed during deployment**

| Aspect | Strength | Limitation |
|---|---|---|
| Liveness Model | High validation accuracy and spoof rejection | Some mobile frames produce unstable predictions |
| Identity Matching | Lightweight embedding comparison | Sensitive to enrollment quality |
| User Workflow | Integrated registration and verification | Browser-camera and network conditions affect usability |
| Deployment | Local and mobile-accessible | Temporary tunnel links are unstable |

# 7 Conclusions, Recommendations and Future Work

## 7.1 Conclusion

This dissertation presented **LiveAuth**, a face anti-spoofing authentication system that combines password verification, liveness detection, and embedding-based identity verification within a web application. The project successfully demonstrates how deep learning can be integrated into a practical authentication pipeline rather than treated only as a standalone model.

The anti-spoofing component, based on a transfer-learning ResNet-18 architecture trained on the LCC_FASD dataset, achieved **97.01% validation accuracy**. The system further incorporated secure password handling, live enrollment checks, face embedding generation, claimant-based identity verification, and browser-based interaction. These components collectively improved the robustness of the authentication process against common presentation attacks.

Overall, the work confirms that a layered authentication architecture is more secure and practically meaningful than appearance-only face recognition. The project therefore meets its primary objectives and provides a solid foundation for future expansion.

## 7.2 Recommendations

Based on the findings of this work, the following recommendations are made:

1. The final thesis should present both benchmark metrics and deployment observations to reflect the real behavior of the system.
2. Additional evaluation should be performed on more diverse devices, lighting conditions, and users.
3. Threshold calibration should be continued using a larger validation set collected under deployment conditions.
4. The system should be packaged into a more stable deployment mechanism for mobile access rather than temporary public tunnels.

## 7.3 Future Work

The following future improvements are suggested:

1. Incorporation of temporal liveness cues such as micro-movements or remote photoplethysmography.
2. Use of multimodal sensors such as infrared or depth cameras when available.
3. Expansion of the evaluation protocol to include cross-dataset and cross-device testing.
4. Development of a more sophisticated presentation attack detector using dedicated anti-spoofing architectures such as CDCN or transformer-based models.
5. Implementation of persistent session management, audit logging, and stronger deployment security.
6. Conversion of the current prototype into a production-ready service with stable HTTPS hosting and device-adaptive inference.

# References

[Amos et al., 2016] Amos, B., Ludwiczuk, B., and Satyanarayanan, M. (2016). *OpenFace: A General-Purpose Face Recognition Library with Mobile Applications*. CMU School of Computer Science, Technical Report CMU-CS-16-118.

[Timoshenko et al., 2019] Timoshenko, D., Simonchik, K., Shutov, V., Zhelezneva, P., and Grishkin, V. (2019). *Large Crowd-Collected Facial Anti-Spoofing Dataset*. In Proceedings of the 2019 Computer Science and Information Technologies Conference, pp. 123-126.

[He et al., 2016] He, K., Zhang, X., Ren, S., and Sun, J. (2016). *Deep Residual Learning for Image Recognition*. Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition, 770-778.

[Liu et al., 2016] Liu, W., Anguelov, D., Erhan, D., Szegedy, C., Reed, S., Fu, C. Y., and Berg, A. C. (2016). *SSD: Single Shot MultiBox Detector*. In *Computer Vision - ECCV 2016*, 21-37.

[Liu et al., 2018] Liu, Y., Jourabloo, A., and Liu, X. (2018). *Learning Deep Models for Face Anti-Spoofing: Binary or Auxiliary Supervision*. Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition, 389-398.

[Schroff et al., 2015] Schroff, F., Kalenichenko, D., and Philbin, J. (2015). *FaceNet: A Unified Embedding for Face Recognition and Clustering*. Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition, 815-823.

[Yu et al., 2020] Yu, Z., Zhao, C., Wang, Z., Qin, Y., Su, Z., Li, X., Zhou, F., and Zhao, G. (2020). *Searching Central Difference Convolutional Networks for Face Anti-Spoofing*. Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, 5295-5305.

[Yu et al., 2023] Yu, Z., Qin, Y., Li, X., Zhao, C., Lei, Z., and Zhao, G. (2023). *Deep Learning for Face Anti-Spoofing: A Survey*. IEEE Transactions on Pattern Analysis and Machine Intelligence, 45(5), 5609-5631.

# Appendix

## Appendix A: Important Implementation Files

- `app.py` - Main application routes and authentication logic
- `inference.py` - Inference engine for face detection, liveness, and identity verification
- `database.py` - SQLite-based user management
- `src/model.py` - CNN and TransferResNet model definitions
- `src/train.py` - Training pipeline for anti-spoofing model
- `src/preprocess.py` - Dataset preprocessing and augmentation
- `src/face_recognition_module/encode_faces.py` - Face embedding generation

## Appendix B: Suggested Screenshots to Include

1. Login page screenshot
2. Registration page screenshot
3. Successful authentication screen
4. Training history figure
5. Confusion matrix figure
6. System architecture diagram

## Appendix C: Suggested Viva and Presentation Points

1. Problem addressed by the project
2. Why face recognition alone is insecure
3. Why anti-spoofing is necessary
4. Why ResNet-18 was selected
5. How class imbalance was handled
6. How the system performs registration and login
7. Validation accuracy and confusion matrix interpretation
8. Deployment limitations and future improvements
