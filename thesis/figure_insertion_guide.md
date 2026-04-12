# Figure Insertion Guide for Thesis

Use this guide while converting the thesis draft into the final Word or PDF document.

## Ready-Made Figures Already Available

### Figure 4.1

- **Chapter:** 4 System Design and Architecture
- **Section:** 4.1 Overall System Architecture
- **File to insert:** [System_Architecture_Diagram.png](C:/Users/hrush/Desktop/anti%20face%20spoofing%20project/System_Architecture_Diagram.png)
- **Caption to use:** Figure 4.1: Overall system architecture of LiveAuth showing the interaction between the browser interface, FastAPI backend, inference engine, database, embedding store, and trained model assets.

### Figure 5.1

- **Chapter:** 5 System Development, Testing and Validation
- **Section:** 5.4 Training Behavior
- **File to insert:** [training_history.png](C:/Users/hrush/Desktop/anti%20face%20spoofing%20project/training_history.png)
- **Caption to use:** Figure 5.1: Training and validation history of the liveness model showing loss convergence, validation accuracy, and the effect of adaptive learning-rate scheduling.

### Figure 5.2

- **Chapter:** 5 System Development, Testing and Validation
- **Section:** 5.4 Training Behavior
- **File to insert:** [confusion_matrix.png](C:/Users/hrush/Desktop/anti%20face%20spoofing%20project/confusion_matrix.png)
- **Caption to use:** Figure 5.2: Confusion matrix of the final validation run showing the classification performance of the anti-spoofing model on real and spoof samples.

## Figures You Should Add Manually as Screenshots

### Figure 5.3

- **Chapter:** 5 System Development, Testing and Validation
- **Section:** 5.6 Interface Validation
- **What to capture:** Login page showing username-password stage and face-scan stage
- **Best source:** Use the current working app in browser
- **Caption to use:** Figure 5.3: Login interface of the developed web application showing the two-stage authentication flow with credential verification followed by face scan.

### Figure 5.4

- **Chapter:** 5 System Development, Testing and Validation
- **Section:** 5.6 Interface Validation
- **What to capture:** Registration page with personal details form and face enrollment screen
- **Caption to use:** Figure 5.4: Registration interface of the developed web application used to capture user details and multiple facial enrollment images.

### Optional Figure 5.5

- **Chapter:** 5 System Development, Testing and Validation
- **Suggested section:** 5.6 Interface Validation or 5.5 Functional Validation
- **What to capture:** Successful authentication screen showing user login success
- **Caption to use:** Figure 5.5: Successful authentication screen displayed after password verification, liveness confirmation, and identity matching.

### Optional Figure 5.6

- **Chapter:** 6 Discussion of Results
- **Suggested section:** 6.3 Practical Deployment Observations
- **What to capture:** Spoof rejection screen or failed spoof attempt screen
- **Caption to use:** Figure 5.6: Example of spoof detection during live system testing, where the application rejected a suspicious or non-live facial presentation.

## Diagram-Style Figures You Can Keep as Text or Rebuild as SmartArt

These are currently written as flow descriptions in the thesis draft. You can either leave them as textual descriptions or convert them into simple SmartArt diagrams in Word.

### Figure 1.1

- **Chapter:** 1 Introduction
- **Section:** 1.1 Background / 1.3 Proposed workflow mention
- **Current draft content:** Conceptual workflow of the proposed authentication system
- **Recommended visual form:** Simple process flow
- **Caption to use:** Figure 1.1: Conceptual workflow of the proposed authentication system from user registration to live authentication and session creation.

### Figure 4.2

- **Chapter:** 4 System Design and Architecture
- **Section:** 4.2 Registration Architecture
- **Recommended visual form:** Flowchart
- **Caption to use:** Figure 4.2: Registration workflow showing browser capture, live enrollment validation, image storage, embedding generation, and inference engine reload.

### Figure 4.3

- **Chapter:** 4 System Design and Architecture
- **Section:** 4.3 Login and Live Verification Architecture
- **Recommended visual form:** Flowchart
- **Caption to use:** Figure 4.3: Login and live verification workflow showing credential validation, multi-frame capture, liveness detection, identity verification, and session creation.

## Minimum Required Figure Set

If you are short on time, add these first:

1. Figure 4.1 using `System_Architecture_Diagram.png`
2. Figure 5.1 using `training_history.png`
3. Figure 5.2 using `confusion_matrix.png`
4. Figure 5.3 login screenshot
5. Figure 5.4 registration screenshot

## Best Complete Figure Set

If possible, add all of these:

1. Figure 1.1 conceptual workflow diagram
2. Figure 4.1 system architecture diagram
3. Figure 4.2 registration workflow diagram
4. Figure 4.3 login workflow diagram
5. Figure 5.1 training history
6. Figure 5.2 confusion matrix
7. Figure 5.3 login screen
8. Figure 5.4 registration screen
9. Figure 5.5 successful login screen
10. Figure 5.6 spoof detection screen
