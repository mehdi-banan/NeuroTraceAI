# NeuroTrace AI
### An Intelligent Framework for EEG Signal Processing, Motor Imagery Analysis, and Cross-Subject Evaluation

<p align="center">
  <strong>Advanced EEG Research | Machine Learning | Computational Neuroscience</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12-blue?logo=python" />
  <img src="https://img.shields.io/badge/EEG-Analysis-purple" />
  <img src="https://img.shields.io/badge/MNE-Python-green" />
  <img src="https://img.shields.io/badge/Machine%20Learning-CSP%20%2B%20LDA-orange" />
  <img src="https://img.shields.io/badge/Status-Research%20Project-blueviolet" />
</p>

---

## 1. Overview

**NeuroTrace AI** is a research-oriented EEG analysis framework designed for the systematic investigation of brain signals associated with motor imagery tasks.

The platform integrates EEG preprocessing, signal visualization, feature extraction, machine learning classification, and subject-wise performance evaluation into a unified analytical environment.

Its primary objective is to provide a reproducible computational framework for studying motor imagery EEG patterns and evaluating the generalization capabilities of machine learning models across multiple subjects.

The current implementation focuses on a classical machine learning pipeline based on **Common Spatial Patterns (CSP)** and **Linear Discriminant Analysis (LDA)**.

---

## 2. Core Architecture

The NeuroTrace AI framework is organized around the following analytical pipeline:

```text
              EEG DATASET
                   |
                   v
          EDF DATA ACQUISITION
                   |
                   v
          SIGNAL PREPROCESSING
                   |
                   v
          FILTERING & CHANNEL
             SELECTION
                   |
                   v
             EPOCHING
                   |
                   v
       MOTOR IMAGERY LABELING
                   |
                   v
       CSP FEATURE EXTRACTION
                   |
                   v
        LDA CLASSIFICATION
                   |
                   v
       SUBJECT-WISE EVALUATION
                   |
                   v
        PERFORMANCE ANALYSIS
                   |
                   v
       RESULTS & VISUALIZATION
```

---

## 3. Research Capabilities

### EEG Signal Processing
- EDF file ingestion and analysis.
- EEG channel selection.
- Configurable band-pass filtering.
- Signal inspection and visualization.
- Power Spectral Density (PSD) analysis.
- EEG topographic visualization.

### Motor Imagery Analysis
- Identification of motor imagery events.
- T1 and T2 event-based classification.
- Epoch extraction and organization.
- Multi-subject dataset handling.

### Machine Learning
- Common Spatial Patterns (CSP).
- Linear Discriminant Analysis (LDA).
- Feature-based EEG classification.
- Subject-independent evaluation.

### Cross-Subject Generalization
The framework supports **Leave-One-Subject-Out (LOSO)** evaluation to investigate how well a trained model generalizes to an unseen participant.

This evaluation strategy helps reduce overly optimistic estimates that may arise from randomly mixing samples from the same subject across training and testing sets.

---

## 4. Dataset

The project is designed to work with the:

**PhysioNet EEG Motor Movement/Imagery Dataset (EEGMMIDB)**

Dataset source:

https://physionet.org/content/eegmmidb/

The current experimental protocol focuses on motor imagery recordings:

- R04
- R08
- R12

The analysis uses the T1 and T2 event annotations to distinguish between left-fist and right-fist motor imagery tasks.

The framework is designed to accommodate recordings from multiple participants.

---

## 5. Evaluation Metrics

Model performance can be examined using multiple classification metrics:

| Metric | Purpose |
|---|---|
| Accuracy | Overall classification correctness |
| Balanced Accuracy | Performance across classes |
| Precision | Reliability of positive predictions |
| Recall | Sensitivity to target classes |
| F1-Score | Balance between precision and recall |
| Confusion Matrix | Detailed classification errors |

Results are evaluated using subject-wise validation to provide a more meaningful assessment of cross-participant generalization.

---

## 6. Technology Stack

| Technology | Application |
|---|---|
| Python | Core programming language |
| MNE-Python | EEG signal processing |
| NumPy | Numerical computation |
| SciPy | Signal processing |
| Pandas | Data management |
| Scikit-learn | Machine learning |
| Matplotlib | Scientific visualization |
| Streamlit | Interactive research interface |

---

## 7. Installation

Clone the repository:

```bash
git clone https://github.com/mehdi-banan/NeuroTraceAI.git
cd NeuroTraceAI
```

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## 8. Running the Application

Launch the research interface:

```bash
streamlit run app.py
```

The application will be available through the local Streamlit address displayed in the terminal.

---

## 9. Project Structure

```text
NeuroTraceAI/
│
├── app.py
├── requirements.txt
├── README.md
├── README_FA.md
├── QA_REPORT_FA.md
│
└── data/
    └── .gitkeep
```

---

## 10. Research Methodology and Reproducibility

NeuroTrace AI emphasizes methodological transparency and reproducibility.

Important design considerations include:

- Subject-aware data organization.
- Explicit event-based epoch extraction.
- Consistent preprocessing configurations.
- Separation of training and testing subjects.
- Detection of duplicate subject/run combinations.
- Validation of analysis configurations before displaying results.

These considerations are intended to reduce common sources of experimental bias and improve the reliability of EEG classification experiments.

---

## 11. Development Roadmap

The following research directions are potential future extensions and are not claimed as completed features.

- Deep learning architectures such as EEGNet.
- Advanced EEG feature representations.
- Expanded multi-subject experiments.
- Retrieval-Augmented Generation (RAG) for scientific literature.
- Research-oriented AI agents.
- Extended explainability and model interpretation.
- Additional cross-subject and cross-session evaluation strategies.

---

## 12. Scientific Scope and Limitations

NeuroTrace AI is an experimental research software project.

It is intended for computational neuroscience research, EEG signal analysis, and machine learning experimentation.

**It is not a clinically validated medical device and must not be used for medical diagnosis or clinical decision-making.**

The reliability and generalizability of experimental findings depend on dataset quality, sample size, preprocessing decisions, and evaluation methodology.

---

## 13. Author

**Mehdi Banan**

Project: NeuroTrace AI

GitHub: https://github.com/mehdi-banan/NeuroTraceAI

---

<p align="center">
  <strong>NEUROTRACE AI</strong><br/>
  <em>Exploring Neural Signals Through Computational Intelligence</em>
</p>
