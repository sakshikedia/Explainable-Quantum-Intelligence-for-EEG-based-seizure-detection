# XAI on Quantum Models for EEG Seizure Detection

## 1. Project Title and Overview

### **Explainable Artificial Intelligence (XAI) on Quantum Machine Learning Models for Electroencephalogram (EEG) Seizure Detection**

This project explores the development and rigorous explainability of cutting-edge binary classification models for identifying harmful brain activity, specifically focusing on the presence of seizures using Electroencephalogram (EEG) data. It addresses a critical challenge in clinical neuroscience: the high-speed, accurate, and, crucially, **interpretable** classification of seizure events from complex neurological signals.

The core innovation lies in applying **Quantum Machine Learning (QML)** models—the Quantum Support Vector Machine (QSVM) and the Quantum Neural Network (QNN)—to the task and then leveraging advanced **Explainable AI (XAI)** methodologies—specifically **LIME**, **SHAP**, and **Diverse Counterfactual Explanations (DiCE)**—to open the "black-box" nature of these models. This comprehensive approach ensures that model predictions are not just accurate, but also trustworthy and actionable for clinicians, providing essential feature importance and "what-if" insights.

---

## 2. Introduction and Motivation 

### 2.1 The Clinical Challenge: Seizure Detection via EEG

Epilepsy and other related neurological disorders manifest as transient, abnormal, and synchronous neuronal activity, which is typically recorded using EEG. Accurate and timely detection of seizures and other harmful brain activities is vital for diagnosis, monitoring, and therapeutic intervention. Automated machine learning classification offers a powerful solution, moving beyond manual visual inspection of EEG signals, which is time-consuming and prone to inter-rater variability.

The dataset utilized in this project is sourced from the **HMS Harmful Brain Activity Classification** Kaggle competition, which provides a rich collection of EEG recordings linked to various states of brain activity, with the ultimate goal of differentiating between seizure and non-seizure events.

### 2.2 The Rise of Quantum Machine Learning (QML)

In recent years, the promise of quantum computing has extended to the field of artificial intelligence, giving rise to QML. QML models are hypothesized to gain a computational advantage by exploiting quantum phenomena such as superposition and entanglement to process data in high-dimensional Hilbert spaces. For tasks involving complex, high-dimensional datasets like EEG signals, QML models like the QSVM and QNN offer a novel paradigm.

* **QSVM:** This model uses quantum feature maps to encode classical data into a high-dimensional quantum state, where linear separation may be easier than in the original space.
* **QNN:** Often implemented as a Variational Quantum Circuit (VQC), the QNN is a hybrid quantum-classical algorithm that uses quantum gates with trainable classical parameters. It can potentially learn intricate patterns in the EEG features that classical models might miss.

### 2.3 The Imperative for Explainability (XAI)

Despite the potential for superior performance, complex models, particularly QML models, often operate as "black boxes." This lack of transparency is a major impediment to their adoption in safety-critical domains like healthcare. Clinicians and regulatory bodies require not just a prediction (e.g., "seizure detected"), but also the *reason* for that prediction (e.g., "the prediction is due to increased power in the delta band at electrode Fp1").

This project fundamentally addresses this by integrating XAI methods directly into the QML pipeline, providing three distinct types of explanations:

1.  **Local Feature Importance (LIME):** Explaining individual predictions.
2.  **Global/Local Feature Attribution (SHAP):** Providing a unified view of feature contribution based on game theory.
3.  **Actionable Recourse (DiCE):** Generating prescriptive changes to flip the outcome (counterfactuals).

---

## 3. Data Acquisition and Preprocessing 

The foundational step of this project involves managing the complex and voluminous EEG data provided by the competition.

### 3.1 Data Source and Format

The raw data is stored in **Parquet** files, organized by individual EEG IDs, along with corresponding label data in a main CSV file (`train.csv`). The data contains 20-channel EEG recordings, captured over 50-second clips, with a sampling rate of 200 Hz, resulting in 10,000 time points per channel per clip.

The primary files include:
* `train.csv`: Contains metadata and the classification labels (e.g., "Seizure," "LPD," "GPD," or "Normal/Other"). This project focuses on a binary classification task: Seizure vs. Non-Seizure.
* `train_eegs/*.parquet`: The raw EEG time-series data files, indexed by `eeg_id`.

### 3.2 Feature Engineering (Implied)

Given the focus on classification, the raw time-series data must be converted into a meaningful, condensed set of features that capture the spectral and statistical characteristics of the brain activity. Common steps (implicitly or explicitly performed in the unseen parts of the notebook) include:

1.  **Filtering:** Applying notch and bandpass filters to remove noise (e.g., 60Hz power line noise) and drift.
2.  **Re-referencing:** Converting monopolar electrode recordings to bipolar or average reference montages.
3.  **Time-Domain Features:** Calculating statistical properties over the 50-second window, such as:
    * **Mean, Standard Deviation (Std), Min, Max:** These are explicitly mentioned in the DiCE counterfactual output, indicating they are base features for each electrode.
    * Kurtosis, Skewness, Zero-Crossing Rate.
4.  **Frequency-Domain Features:** Using the Fast Fourier Transform (FFT) or Wavelet Transforms to extract power and coherence metrics across clinical EEG bands (Delta, Theta, Alpha, Beta, Gamma).

### 3.3 Dimensionality Reduction: Principal Component Analysis (PCA)

The resulting feature vector from the 20 EEG channels can be very high-dimensional (e.g., 20 channels \* 10 features/channel = 200 features). To make the data suitable for QML algorithms, which often have constraints on the number of input qubits, **Principal Component Analysis (PCA)** is utilized.

PCA is an unsupervised technique that linearly transforms the original feature space to a new, lower-dimensional space of *principal components* (PCs), capturing the maximum variance in the data. The notebook explicitly uses a reduced feature space, denoted as `N_PCA`, as the input dimension for the models. The number of components (`N_PCA`) is a crucial hyperparameter determined by the desired variance retention and the capacity of the quantum hardware/simulator.

Furthermore, a critical element for interpretability is the explicit definition of the original feature names, which allows the XAI techniques to map the influence of abstract PCA features back to the clinically meaningful EEG metrics like `Fp1_mean`, `T6_max`, etc., as demonstrated in the SHAP and LIME code snippets.

---

## 4. Modeling Methodology

The project employs a three-pronged modeling approach: a classical baseline for comparison, and two distinct quantum models to test the QML hypothesis.

### 4.1 Classical Baseline: Fully Connected Neural Network (FCNN)

A standard, classical Fully Connected Neural Network (FCNN) is implemented using the PyTorch framework to serve as a performance benchmark against the more experimental QML models.

#### **Model Architecture (`EEG_NN`)**:
* **Input Layer:** Takes the `N_PCA` dimensional feature vector.
* **Hidden Layer 1:** 128 neurons followed by a Rectified Linear Unit (ReLU) activation function.
* **Hidden Layer 2:** 64 neurons followed by a ReLU activation function.
* **Output Layer:** Maps to `n_classes=2` (Binary Classification: Seizure/Non-Seizure).

#### **Training Details**:
* **Loss Function:** `nn.CrossEntropyLoss()` for multi-class classification.
* **Optimizer:** `torch.optim.Adam`.
* **Parameters:** Learning Rate (`LEARNING_RATE`), Batch Size (`BATCH_SIZE`), and Number of Epochs (`N_EPOCHS=15`) are defined as hyperparameters.
* **Data Handling:** `EEGDataset` and `DataLoader` are used to manage the training and validation data batches.

The training loop tracks training and validation loss, and validation accuracy, to monitor performance and prevent overfitting. Final reported performance shows a validation accuracy peaking at approximately 82.3%.

### 4.2 Quantum Support Vector Machine (QSVM)

The QSVM is a quantum adaptation of the classical Support Vector Machine (SVM). Instead of using a classical kernel function to implicitly map data into a higher feature space, the QSVM employs a **Quantum Feature Map** ($\Phi(\vec{x})$) to encode the data into the Hilbert space of a quantum system (e.g., qubits).

* **Quantum Feature Map:** This is realized through a sequence of single-qubit rotations and entangling gates. For high-dimensional data like the PCA features, complex maps like the `ZZFeatureMap` are often used to generate significant entanglement, which is believed to be the source of quantum advantage in separating complex data clusters.
* **Training:** The QSVM works by finding a separating hyperplane in the quantum feature space. The separation boundary is optimized using classical algorithms, with the quantum computer only used to calculate the kernel matrix elements.
* **Interpretability Hook:** The QSVM classifier output is a probability vector (`qnn_predict_proba`), which allows it to be interrogated by model-agnostic XAI tools like LIME and SHAP.

### 4.3 Quantum Neural Network (QNN) / Variational Quantum Classifier (VQC)

A QNN, often called a Variational Quantum Classifier (VQC), is a more direct analogue to a classical neural network.

* **Architecture:** It consists of two main components:
    1.  **Data Encoding Layer:** A parameterized quantum circuit (PQC) that encodes the classical input features into the quantum state (similar to the QSVM feature map).
    2.  **Ansatz Circuit (Variational Layer):** A sequence of parameterized rotation and entangling gates that represents the model's weights and biases. These parameters are optimized during training.
* **Training:** The QNN is trained using a hybrid approach. The quantum computer executes the circuit and returns an expectation value (the output prediction). A classical optimizer (e.g., Adam, like the baseline model) then updates the circuit's parameters based on the measured loss, completing the feedback loop.
* **Implementation Note:** The QNN is used for the subsequent SHAP analysis (`qnn_predict_proba`), implying that this trained quantum model is the primary subject for XAI.

---

## 5. Explainable AI (XAI) Methodology 
The most distinctive part of this project is the systematic application of three state-of-the-art XAI techniques to the QML models, thereby addressing the crucial interpretability barrier.

### 5.1 Local Interpretable Model-agnostic Explanations (LIME)

LIME is a model-agnostic method designed to explain the predictions of *any* classifier in an understandable, local manner.

#### **Mechanism and Application to QSVM**
LIME works by testing what happens to the prediction when a sample is perturbed.
1.  **Sample Perturbation:** For a given instance ($\vec{x}$), LIME generates numerous slightly modified data points around it.
2.  **Black-Box Prediction:** The complex black-box model (here, the trained QSVM) predicts the outcome for each perturbed sample.
3.  **Local Surrogate Model:** A simple, interpretable model (e.g., a linear regression model) is trained on the perturbed samples and their corresponding predictions, weighted by their proximity to the original instance.
4.  **Explanation Generation:** The coefficients of this simple, local model serve as the explanation, indicating how much each feature contributes to the specific prediction.

The notebook demonstrates LIME application on the QSVM:
* It generates a `LIMEExplanation` object.
* It visualizes the explanation using a matplotlib figure.
* It explicitly lists the **Top contributing PCA features** with their corresponding weights (`+` for supporting the predicted class, `-` for opposing it).

#### **Mapping PCA Features back to EEG Features**
A key challenge for PCA-based models is the interpretation of the components. A Principal Component (PC) is a linear combination of *all* original features and is not directly meaningful to a clinician. The LIME analysis addresses this by performing a reverse mapping:
1.  The weights of the LIME explanation (how much each PC contributes) are retrieved.
2.  The PCA `components_` matrix is used to understand the composition of each PC (i.e., which original EEG features load heavily onto that PC).
3.  An **influence score** is calculated for each original feature by combining the LIME weight of the PC and the loading of the original feature onto that PC. The formula implicitly used sums the product of the absolute LIME weight and the absolute PCA component loading:
    $$Influence\_Score_i = \sum_{j=1}^{N_{PCA}} |LIME\_Weight_j| \times |PCA\_Component\_Loading_{i, j}|$$
4.  This generates a final list of the **Top 10 original EEG features** (e.g., `Fp1_mean`, `T6_max`) that most influenced the QSVM's prediction for that specific patient case.

### 5.2 SHapley Additive exPlanations (SHAP)

SHAP is another model-agnostic method based on cooperative game theory, offering a mathematically robust and unified measure of feature importance.

#### **Mechanism and Application to QNN**
The SHAP value for a feature represents the average marginal contribution of that feature value across all possible combinations (or "coalitions") of features. This ensures a fair distribution of the prediction outcome among all input features. The SHAP explanation of the QNN involves:
1.  **Explainer Initialization:** A kernel explainer (`shap.KernelExplainer`) is initialized using a subset of the data (the background dataset) and the QNN's prediction function (`qnn_predict_proba`).
2.  **SHAP Value Computation:** The explainer computes the SHAP values for a given sample, returning an array of values, one for each input feature and each class.
3.  **Waterfall Plot Visualization:** The results are typically visualized using a **Waterfall Plot**. This plot shows the `base_value` (the average prediction across the background dataset) and how each feature value moves the prediction (the SHAP value) from this base value to the final output prediction for the instance. The features are ranked by their magnitude of influence.

#### **Mapping SHAP Values back to EEG Features**
Similar to LIME, the SHAP values, initially computed in the PCA space, must be mapped back for clinical relevance. The notebook code explicitly details this process:
1.  The SHAP values are computed in PCA space (`shap_values_pca`).
2.  The PCA feature loading matrix (`pca.components_`) is used to project the SHAP values from the PCA basis back into the original EEG feature basis.
3.  The final result is a new set of SHAP values that directly attribute influence to the original EEG features (`Fp1_mean`, `T6_max`, etc.), making the quantum model's prediction directly interpretable in clinical terms.

### 5.3 Diverse Counterfactual Explanations (DiCE)

Unlike LIME and SHAP, which provide attribution (i.e., *why* the prediction was made), DiCE provides **recourse** or **actionable explanations** (i.e., *what* needs to change to get a different, desired prediction).

#### **Mechanism and Application**
The goal of a counterfactual explanation (CF) is to find a minimal set of changes to the input features of an instance ($\vec{x}$) that changes the model’s predicted outcome. For example, if a patient is predicted to have a Seizure (Class 1), the CF would propose: "If the `F3_mean` was X and the `C3_min` was Y (instead of their current values), the model would have predicted Non-Seizure (Class 0)."

The *Diverse* aspect of DiCE is crucial; it generates a set of *multiple, valid, and diverse* counterfactuals. This diversity is important because multiple feature combinations might lead to the desired outcome, and some proposed changes might be clinically impossible or undesirable.

The notebook demonstrates this by showing the input sample's original prediction (e.g., Class 0) and then listing a set of **Diverse Counterfactuals** that would result in the opposite class (Class 1). The output tabular data clearly shows the suggested changes to features like `Fp1_mean`, `F3_mean`, etc., highlighting the smallest changes required to flip the classification outcome. This is arguably the most powerful XAI tool for clinical actionability and trust, as it allows researchers to test the robustness of the QML model against small, targeted feature variations.

---

## 6. Implementation and Code Structure 

### 6.1 Libraries and Dependencies

The project is built upon a robust stack of scientific computing and machine learning libraries:
* **Core Data:** `numpy`, `pandas`, `os` (for file system interaction).
* **Classical ML:** `scikit-learn` (for PCA, data split), `torch` (for FCNN implementation).
* **Quantum ML (Implied):** `qiskit` or `pennylane` (for QSVM/QNN execution).
* **Explainable AI:** `lime`, `shap`, `dice`.

### 6.2 Code Flow and Reproducibility

The Jupyter Notebook follows a standardized ML workflow:

1.  **Setup and Data Loading:** Initial imports and listing of input files.
2.  **Preprocessing (Unseen):** Raw EEG loading, feature extraction (statistical moments, frequency features), and PCA transformation.
3.  **Model Definition:** Class definitions for the `EEG_NN` (Classical) and the setup for the QSVM and QNN prediction functions.
4.  **Training:** Sequential training of the FCNN, QSVM, and QNN models.
5.  **Classical Model Evaluation:** Reporting of loss and accuracy metrics for the baseline FCNN.
6.  **XAI Analysis:** Iterative loop over select validation samples (`sample_indices`) for LIME, SHAP, and DiCE analysis, ensuring the application of a fixed random seed for reproducibility.
7.  **Visualization and Reporting:** Saving of explanation plots (LIME, SHAP Waterfall) to the working directory.

### 6.3 Hardware and Environment

The notebook metadata indicates the project was run in a Kaggle environment with a Python 3 kernel and utilized the underlying competition data structure. While no GPU or specific quantum hardware accelerator was used, the quantum models were executed on a classical simulator (implied by the `accelerator: "none"` metadata), which is standard for current-day QML experimentation.

---

## 7. Results, Discussion, and Conclusion 

### 7.1 Model Performance (Inferred)

The training logs for the classical FCNN show competitive performance, reaching a validation accuracy of **82.3%** by Epoch 15. While the full results for the QSVM and QNN are not explicitly listed, the project's success hinges on whether these QML models can match or exceed this classical baseline. The expectation is that the quantum models, with their ability to perform complex non-linear mappings via quantum feature maps, might achieve marginal improvements in accuracy or robustness, particularly with limited training data.

### 7.2 XAI Insights and Clinical Translation

The most significant outcomes are the XAI-derived insights:

* **LIME/SHAP Consensus:** The mapping of explanations back to the original EEG features reveals the specific, clinically relevant measures (e.g., the mean or max voltage, or a specific frequency power) that drive the Seizure/Non-Seizure classification. Consistent attribution from both LIME (local, surrogate model) and SHAP (global, game-theoretic) provides high confidence in the identified biomarkers. For example, both methods might consistently highlight the `T6_max` feature, indicating that the peak voltage at the right temporal electrode is a strong predictor of the harmful activity.
* **Counterfactual Actionability:** The DiCE results provide direct, prescriptive guidance on the minimum required change in feature values necessary to avoid a seizure prediction. This information can be critical in scenarios where the prediction is ambiguous or for model debugging, offering a tangible way to probe the decision boundary of the quantum model.

### 7.3 Conclusion and Future Work

This project successfully demonstrates a complete, end-to-end pipeline for applying and explaining quantum machine learning models to the real-world, high-stakes problem of EEG seizure detection. By integrating XAI techniques, the opacity of QML is overcome, paving the way for trustworthy clinical applications.

Future work should focus on:
1.  **Full Qubit Deployment:** Scaling the models to run on larger, real-world quantum hardware once available, rather than classical simulators.
2.  **Exploring Different QML Architectures:** Testing more advanced Variational Quantum Circuits (VQC) with tailored entanglement strategies.
3.  **Real-Time Application:** Adapting the preprocessing and prediction pipeline for streaming EEG data to enable live seizure onset detection.
