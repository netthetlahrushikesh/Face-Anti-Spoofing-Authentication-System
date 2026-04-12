# Final Thesis Presentation Content

This file follows the structure given in [Instructions- PPT slide.docx](C:/Users/hrush/Downloads/Instructions-%20PPT%20slide.docx), which asks for approximately **15 slides** and requests references in **IEEE style**.

## Slide 1: Title Slide

**Title:** LiveAuth: A Face Anti-Spoofing Authentication System Using Deep Learning and Facial Embeddings  
**Presented by:** NETTHETLA HRUSHIKESH and CHINTA SAIDEEP  
**Registration Numbers:** 2024026367, 2024010598  
**Programme:** M.Sc. Data Science  
**Supervisor:** Sasivardhan Thota (GSS - Department of Mathematics)  
**Presentation Date:** [Fill Presentation Date]

**Include at the bottom:** Introduction, objectives, literature review, data, methodology, architecture, results, conclusion, and references.

## Slide 2: Introduction and Problem Origin

- Biometric authentication is convenient and contactless.
- Face-recognition systems are increasingly used in real-world applications.
- However, many systems are vulnerable to presentation attacks such as printed photos and replayed images.
- This creates a need for anti-spoofing-based secure authentication.

**Speaker note:** Explain how the problem originates from the weakness of face recognition alone in real applications such as attendance, access control, and secure login.

## Slide 3: Objectives

1. Develop a web-based anti-spoofing authentication system.
2. Train a deep learning model to classify `real` vs `spoof` faces.
3. Integrate password verification, liveness detection, and identity matching.
4. Evaluate both model performance and practical deployment behavior.

## Slide 4: Literature Review I

- Face anti-spoofing has evolved from handcrafted texture methods to deep learning methods.
- Modern research focuses on presentation attack detection, domain generalization, and robust real-world deployment.
- Auxiliary supervision and temporal cues have been shown to improve anti-spoofing performance.

**Suggested citations:** [1], [2]

## Slide 5: Literature Review II

- Residual networks provide strong feature extraction for image classification tasks.
- Face embeddings enable lightweight identity verification using distance-based matching.
- Large benchmark datasets such as LCC_FASD support training and evaluation of anti-spoofing models.

**Suggested citations:** [3], [4], [5]

## Slide 6: Data Description

- **Dataset used:** LCC_FASD
- **Classes:** `real` and `spoof`
- **Image size after preprocessing:** 224 x 224
- **Challenge:** Class imbalance between spoof and real samples
- **Preprocessing steps:**
  - resizing,
  - targeted augmentation on real class,
  - train/validation/test split usage,
  - normalization for model input

**Speaker note:** Mention that data preprocessing was important because the dataset was imbalanced.

## Slide 7: Methodology I

### Development Methodology

- Problem definition and requirements analysis
- Dataset preparation and augmentation
- Deep learning model development
- System integration with web application
- Testing, mobile validation, and iterative improvement

### Core Pipeline

User registration -> live enrollment -> embedding generation -> password login -> liveness verification -> identity matching -> session creation

## Slide 8: Methodology II

### Mathematical / Model-Oriented Details

- Binary classification problem:
  - output classes = `real`, `spoof`
- Loss function:
  - class-weighted cross-entropy
  - label smoothing = 0.1
- Optimization:
  - Adam optimizer
  - ReduceLROnPlateau scheduler
  - early stopping
- Data balancing:
  - WeightedRandomSampler

**Speaker note:** Explain that these choices improve convergence and reduce bias toward the majority class.

## Slide 9: Architecture of DL Model I

### Final Model Used

- TransferResNet based on ResNet-18
- Pretrained visual features reused through transfer learning
- Final fully connected layer replaced for binary classification
- Dropout added before classification output

### Why ResNet-18?

- Better feature extraction than a shallow CNN
- Faster convergence through transfer learning
- Good balance between performance and implementation simplicity

## Slide 10: Architecture of DL Model II

### Runtime Inference Components

- Face detection using Caffe SSD
- Liveness prediction using TransferResNet
- Identity verification using OpenFace embeddings
- Claimant-based verification using enrolled user encodings

### Security Logic

- Password verified first
- Liveness checked before identity approval
- Identity matched only against the claimed user

## Slide 11: Results I - Model Performance

- Final validation accuracy: **97.01%**
- Real-class precision: **90.13%**
- Real-class recall: **87.90%**
- Spoof-class precision: **98.08%**
- Spoof-class recall: **98.47%**
- Macro F1-score: **93.64%**

**Visual to add:** `training_history.png`

## Slide 12: Results II - Confusion Matrix

### Confusion Matrix Values

- Real predicted as real: 356
- Real predicted as spoof: 49
- Spoof predicted as real: 39
- Spoof predicted as spoof: 2504

### Interpretation

- Strong spoof rejection performance
- Some genuine-user rejection still occurs
- Security is improved, but user convenience remains a trade-off

**Visual to add:** `confusion_matrix.png`

## Slide 13: Results III - System Output and Deployment

- Registration workflow implemented successfully
- Live enrollment validation added
- Password hashing and SQLite storage integrated
- Browser-based login and face scan operational
- Mobile testing performed through HTTPS tunnels
- Practical challenges observed:
  - tunnel instability,
  - frame upload delays,
  - lighting-dependent liveness fluctuation

**Visuals to add:**
- Login interface screenshot
- Registration interface screenshot
- Success or spoof-rejection screenshot

## Slide 14: Conclusion and Future Plan

### Conclusion

- The project successfully developed an integrated face anti-spoofing authentication system.
- A ResNet-18 transfer-learning-based model improved the liveness component significantly.
- The final system combines password verification, liveness detection, and identity matching in a practical web workflow.

### Future Plan

- Add temporal liveness cues
- Improve cross-device robustness
- Evaluate on more diverse users and environments
- Move toward stable production-grade deployment

## Slide 15: References

Use IEEE style only, as instructed in the departmental PPT document. Use numerical citations in square brackets in the speaker script and keep the reference list numbered in order of appearance.

### Suggested Reference Slide Content

[1] Y. Liu, A. Jourabloo, and X. Liu, “Learning deep models for face anti-spoofing: Binary or auxiliary supervision,” in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit.*, 2018, pp. 389–398.  
[2] Z. Yu, Y. Qin, X. Li, C. Zhao, Z. Lei, and G. Zhao, “Deep learning for face anti-spoofing: A survey,” *IEEE Trans. Pattern Anal. Mach. Intell.*, vol. 45, no. 5, pp. 5609–5631, 2023.  
[3] K. He, X. Zhang, S. Ren, and J. Sun, “Deep residual learning for image recognition,” in *Proc. IEEE Conf. Comput. Vis. Pattern Recognit.*, 2016, pp. 770–778.  
[4] B. Amos, B. Ludwiczuk, and M. Satyanarayanan, *OpenFace: A General-Purpose Face Recognition Library with Mobile Applications*. Pittsburgh, PA, USA: CMU School of Computer Science, 2016.  
[5] D. Timoshenko, K. Simonchik, V. Shutov, P. Zhelezneva, and V. Grishkin, “Large crowd-collected facial anti-spoofing dataset,” in *Proc. Computer Science and Information Technologies Conf.*, 2019, pp. 123–126.  
[6] W. Liu, D. Anguelov, D. Erhan, C. Szegedy, S. Reed, C.-Y. Fu, and A. C. Berg, “SSD: Single Shot MultiBox Detector,” in *Comput. Vis. - ECCV 2016*, 2016, pp. 21–37.  
[7] F. Schroff, D. Kalenichenko, and J. Philbin, “FaceNet: A unified embedding for face recognition and clustering,” in *Proc. IEEE Conf. Comput. Vis. Pattern Recognit.*, 2015, pp. 815–823.

## Important Note

The PPT instruction file has one numbering inconsistency where it mentions that the ninth slide should include references. Based on the full ordered sequence in the same document, **references clearly belong on Slide 15**, and this presentation draft follows that complete sequence.
