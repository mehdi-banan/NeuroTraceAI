# NeuroTrace AI — Multi-Subject Motor Imagery EEG Analysis

A reproducible Python pipeline for multi-subject EEG preprocessing, event-locked epoching, CSP–LDA classification, and subject-independent evaluation on EDF recordings.

## Scope

This repository implements a research analysis workflow for motor-imagery EEG. It is not clinically validated and is not intended for diagnosis or clinical decision-making.

## Implemented methods

- EDF ingestion with MNE-Python; batch upload or local `data/` directory.
- Subject/run metadata parsed from filenames such as `S001R04.edf`, with editable metadata table.
- Common-channel selection across recordings.
- Resampling to the lowest sampling frequency among selected files when required.
- Configurable IIR band-pass filtering and event-locked epoch extraction.
- EEGMMIDB motor-imagery run selection: R04, R08, and R12.
- Event mapping for these runs: T1 = left-fist imagery; T2 = right-fist imagery.
- CSP feature extraction followed by shrinkage LDA.
- Leave-One-Subject-Out (LOSO) cross-validation, grouping all recordings and epochs from a subject into the same held-out fold.
- Epoch-pooled metrics, per-subject fold metrics, confusion matrix, and CSV exports.
- Signal visualization, Welch PSD, and scalp topography where electrode positions are available.

## Dataset and protocol

The expected dataset is the PhysioNet EEG Motor Movement/Imagery Database (EEGMMIDB). Use only recordings whose task/run protocol matches the event mapping implemented here. For the left/right fist motor-imagery experiment, the application admits R04, R08, and R12. Other runs are excluded from model epoching to avoid applying the left/right mapping to a different task.

The filename convention is:

```text
S001R04.edf
S001R08.edf
S001R12.edf
S002R04.edf
S002R08.edf
S002R12.edf
...
```

`S001` identifies the participant and `R04` identifies the run. If filenames do not follow this convention, correct the participant and run fields in the application before analysis. Do not assign different participants the same subject identifier.

## Evaluation design

LOSO cross-validation holds out every recording and epoch belonging to one participant at a time. The held-out participant is not used to fit CSP or LDA in that fold. This evaluates cross-participant transfer within the selected dataset; it does not establish clinical validity or broad population generalization. Report the number of participants, runs, retained epochs, class balance, preprocessing parameters, and per-participant results with any publication.

The pooled metrics weight each retained epoch equally. The reported mean subject-level balanced accuracy weights each evaluated participant equally. Participants lacking both classes in a required train/test partition may be skipped and are listed in the results.

## Installation (Ubuntu)

```bash
cd ~/Downloads
unzip -o NeuroTraceAI_v4.1_DEBUGGED.zip
cd ~/Downloads/NeuroTraceAI
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
streamlit run app.py
```

If `.venv` already exists, activate it and install the updated requirements rather than recreating it:

```bash
cd ~/Downloads/NeuroTraceAI
source .venv/bin/activate
python -m pip install -r requirements.txt
streamlit run app.py
```

## Project structure

```text
NeuroTraceAI/
├── app.py
├── requirements.txt
├── README_FA.md
└── data/          # place local EDF files here; do not commit private recordings
```

## Reproducibility notes

Record the exact dataset release, subject IDs, run IDs, channel set, sampling frequency, filter band, epoch window, software versions, and evaluation outputs. Do not compare scores across experiments unless these settings and the participant split are comparable.

## Current model scope

The implemented classifier is CSP + LDA. EEGNet, retrieval-augmented literature search, and multi-agent interpretation are not included in this release.


## مرکز یادگیری و راهنمای نمودارها

در نسخه آموزشی، یک تب مستقل با عنوان «آموزش و راهنما» اضافه شده است. این بخش مبانی EEG، کانال‌ها، فیلترگذاری، Epoch، PSD، Topomap، Motor Imagery، CSP، LDA، LOSO و معیارهای ارزیابی را توضیح می‌دهد. برای نمودارهای سیگنال، PSD، Topomap و Confusion Matrix نیز راهنمای تفسیر درون‌برنامه‌ای ارائه می‌شود.

اگر هنوز فایل EDF بارگذاری نشده باشد، صفحه شروع یک راهنمای مقدماتی و نمونه سیگنال شماتیک را نمایش می‌دهد. نمونه شماتیک، داده واقعی آزمودنی نیست.

راهنمای تفصیلی فارسی: `LEARNING_GUIDE_FA.md`
