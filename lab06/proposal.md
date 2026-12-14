# Individual Project Proposal

**Project Title:** SMS Spam & Scam Detective – Lightweight Machine Learning Message Classifier

**Student:** Winnie Okechukwu  
**Student ID:** 70533

## Problem
Classify SMS text messages as either spam or legitimate (ham) using a lightweight machine learning model. The goal is to develop a simple message-detection application that helps users identify potentially unwanted or suspicious messages while operating on a CPU-only device under strict deployment constraints. The application will allow users to enter a message and receive an instant prediction.

## Dataset
UCI SMS Spam Collection, obtained from the UCI Machine Learning Repository. The dataset contains 5,574 English SMS messages: 4,827 legitimate messages and 747 spam messages. I will split the dataset using stratified sampling into approximately 70% training, 15% validation and 15% testing data to preserve the class distribution. Text preprocessing and TF-IDF vectorization will be used to convert messages into numerical features. License: CC BY 4.0. Known limitations: the dataset is relatively old, contains only English messages and has an imbalanced distribution between legitimate and spam messages. It does not explicitly distinguish scams from other types of spam, so the model will identify potentially suspicious messages rather than verify actual fraud.

Dataset: https://archive.ics.uci.edu/dataset/228/sms+spam+collection

## Success metric
The primary success metric will be the spam-class F1-score, supported by precision, recall and overall accuracy. The target is an F1-score of at least 0.90 while maintaining acceptable performance after optimization. Baseline: an unpruned Decision Tree classifier using TF-IDF features, with its actual test F1-score, median latency and complete pipeline size recorded after training.

## Deployment constraints
- Median single-message inference latency of 50 ms or less on CPU, measured using 1 warm-up run followed by the median of 100 runs at batch size 1.
- Complete saved model pipeline (TF-IDF vectorizer and classifier) must be 5 MB or less on disk.

## Planned optimization
Cost-complexity pruning. I will first train an unpruned Decision Tree classifier as the baseline, then apply pruning using the `ccp_alpha` parameter to remove unnecessary branches and reduce model complexity. I will tune the pruning parameter using the validation set only. I will compare the original and pruned models based on F1-score, precision, recall, inference latency and complete pipeline size to determine whether the optimized model meets the deployment constraints while maintaining reliable classification performance.

## Plan and risks
1. Reproduce the baseline using the Lab 6 pipeline (YAML configuration, MLflow and random seed 42).
2. Download and preprocess the dataset, then train the baseline TF-IDF + Decision Tree classifier.
3. Apply cost-complexity pruning and evaluate the optimized model against the baseline.
4. Measure model size and CPU inference latency, then deploy the final model using a simple Streamlit application.
5. Prepare the model card, data card and final experimental comparison.

**Risk:** The dataset is relatively small and imbalanced, which may cause the model to perform better on legitimate messages than spam messages. Pruning may also reduce classification performance. I will address this through stratified splitting, F1-score evaluation and validation-based parameter tuning. Since the dataset is older, the model may not recognise newer scam techniques. I will report this limitation honestly.